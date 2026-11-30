//! Port of src/app/hand-plausibility.ts: which hand detections may drive the
//! avatar. The hand landmarker finds "hands" that are not there, above all in
//! a dim room: a shadowed face, hair, a collar or the back of a chair,
//! sometimes two at once, and the avatar then holds its hands up in front of
//! its face. Its own thresholds alone cannot stop that without losing real
//! hands, so each detection is also checked against what a hand in front of a
//! webcam looks like, and a new hand has to be seen for a moment before it is
//! shown. Pure and allocation-free. Keep the two files in step.

use crate::light::LightMode;

/// The hand models' thresholds per light mode (web `handConfidence`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandConfidence {
    /// Palm detector score.
    pub detection: f32,
    /// Hand landmark model presence score.
    pub presence: f32,
    /// MediaPipe's `minTrackingConfidence`: the IoU above which a new palm is
    /// the same hand as a tracked one (`HandModelOptions::min_tracking_iou`).
    pub tracking: f32,
}

/// The thresholds were 0.4 for all three, which let a dim face or hair
/// through as a hand. Low light is stricter, not looser: there the phantoms
/// come, and a real raised hand still scores well above these.
pub fn hand_confidence(mode: LightMode) -> HandConfidence {
    match mode {
        LightMode::Low => HandConfidence { detection: 0.65, presence: 0.7, tracking: 0.55 },
        LightMode::High => HandConfidence { detection: 0.6, presence: 0.65, tracking: 0.5 },
        LightMode::None => HandConfidence { detection: 0.55, presence: 0.6, tracking: 0.5 },
    }
}

/// The face as the face landmarker saw it last, in frame units (0..1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceRegion {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    /// The aspect-corrected distance between the eyes (`FacePost::face_scale`).
    pub scale: f32,
}

impl FaceRegion {
    /// The bounding box of the face mesh; None when a point is not finite or the scale is not positive.
    pub fn of_points(points: &[[f32; 3]], scale: f32) -> Option<Self> {
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for p in points {
            // Comparisons skip NaN; the sum below catches it.
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
            if !(p[0].is_finite() && p[1].is_finite()) {
                return None;
            }
        }
        ((min_x + min_y + max_x + max_y).is_finite() && scale > 0.0).then_some(Self { min_x, min_y, max_x, max_y, scale })
    }
}

/// Why a detection does not drive the avatar (debug).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub enum HandRejection {
    /// Missing or non-finite landmarks.
    Invalid,
    /// Too small, or out of proportion to the face.
    Size,
    /// Not shaped like a hand (fingers too long, points bunched up).
    Shape,
    /// A new detection on the face without a very sure score.
    Face,
    /// A new detection with a low handedness score.
    Score,
    /// The same hand found twice.
    Duplicate,
    /// A new hand still proving itself (see [`HandAcquisition`]).
    Acquiring,
}

/// The gate's numbers (web HAND_GATE).
pub struct HandGate {
    /// Palm size over the eye distance: about 1.4 at the face's distance; nearer the camera is bigger.
    pub min_face_ratio: f32,
    pub max_face_ratio: f32,
    /// Palm size in frame units below which nothing reliable is left.
    pub min_palm: f32,
    /// Longest finger chain over the palm size: a real finger is about one palm long, never three.
    pub max_finger_ratio: f32,
    /// Root-mean-square spread of the 21 points around their centre, over the palm size: a fist is about 0.45.
    pub min_spread: f32,
    /// Mean fingertip distance from the wrist, over the palm size: a fist is about 0.7.
    pub min_reach: f32,
    /// A new hand this much (share of its points) inside the face box needs `face_score`.
    pub face_share: f32,
    pub face_score: f32,
    /// The handedness score a new hand needs (normal / low light).
    pub min_score: f32,
    pub min_score_dark: f32,
    /// Two detections whose wrists and centres are closer than this (palm sizes) are one hand.
    pub duplicate_distance: f32,
    /// A new hand must be seen in this many detections in a row, over at least this long (ms, normal / low light).
    pub acquire_count: u32,
    pub acquire_ms: f64,
    pub acquire_ms_dark: f64,
}

pub const HAND_GATE: HandGate = HandGate {
    min_face_ratio: 0.5,
    max_face_ratio: 6.0,
    min_palm: 0.015,
    max_finger_ratio: 3.0,
    min_spread: 0.22,
    min_reach: 0.35,
    face_share: 0.6,
    face_score: 0.9,
    min_score: 0.55,
    min_score_dark: 0.65,
    duplicate_distance: 0.5,
    acquire_count: 3,
    acquire_ms: 180.0,
    acquire_ms_dark: 280.0,
};

/// One detection's measures, from its image landmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandShape {
    /// Palm size in aspect-corrected frame units.
    pub palm: f32,
    /// Centre of the 21 points (frame units).
    pub center_x: f32,
    pub center_y: f32,
    /// Longest finger chain over the palm size.
    pub finger_ratio: f32,
    /// Root-mean-square spread of the points over the palm size.
    pub spread: f32,
    /// Mean fingertip distance from the wrist over the palm size.
    pub reach: f32,
}

const FINGER_CHAINS: [[usize; 4]; 5] = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

fn finite_points(points: &[[f32; 3]; 21]) -> bool {
    points.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
}

/// Measures a detection (`aspect` = frame height / width); None when a landmark is not finite.
pub fn measure_hand_shape(points: &[[f32; 3]; 21], aspect: f32, world: Option<&[[f32; 3]; 21]>) -> Option<HandShape> {
    if !finite_points(points) || world.is_some_and(|w| !finite_points(w)) {
        return None;
    }
    let distance = |a: usize, b: usize| (points[a][0] - points[b][0]).hypot((points[a][1] - points[b][1]) * aspect);
    let palm = distance(0, 9) * 0.58 + distance(5, 17) * 0.42;
    let (mut center_x, mut center_y) = (0.0f32, 0.0f32);
    for p in points {
        center_x += p[0];
        center_y += p[1];
    }
    center_x /= 21.0;
    center_y /= 21.0;
    let mut spread = 0.0f32;
    for p in points {
        spread += (p[0] - center_x).powi(2) + ((p[1] - center_y) * aspect).powi(2);
    }
    let spread = (spread / 21.0).sqrt();
    let mut longest = 0.0f32;
    let mut reach = 0.0f32;
    for chain in FINGER_CHAINS {
        let length = distance(chain[0], chain[1]) + distance(chain[1], chain[2]) + distance(chain[2], chain[3]);
        longest = longest.max(length);
        reach += distance(0, chain[3]);
    }
    let safe_palm = palm.max(1e-6);
    Some(HandShape { palm, center_x, center_y, finger_ratio: longest / safe_palm, spread: spread / safe_palm, reach: reach / 5.0 / safe_palm })
}

/// Share of the 21 points inside `face`.
pub fn face_share(points: &[[f32; 3]; 21], face: &FaceRegion) -> f32 {
    let inside = points.iter().filter(|p| p[0] >= face.min_x && p[0] <= face.max_x && p[1] >= face.min_y && p[1] <= face.max_y).count();
    inside as f32 / 21.0
}

/// Whether a detection may drive the avatar (None), or why not. `face` is the
/// last face (None when none was seen lately); `score` the handedness score;
/// `established` whether it continues a hand already shown (an established
/// hand may pass in front of the face and keep a lower score).
pub fn judge_hand(points: &[[f32; 3]; 21], shape: Option<&HandShape>, face: Option<&FaceRegion>, score: f32, established: bool, low_light: bool) -> Option<HandRejection> {
    let Some(shape) = shape else { return Some(HandRejection::Invalid) };
    let gate = &HAND_GATE;
    if shape.palm < gate.min_palm {
        return Some(HandRejection::Size);
    }
    if let Some(face) = face
        && face.scale > 0.0
    {
        let ratio = shape.palm / face.scale;
        if ratio < gate.min_face_ratio || ratio > gate.max_face_ratio {
            return Some(HandRejection::Size);
        }
    }
    if shape.finger_ratio > gate.max_finger_ratio || shape.spread < gate.min_spread || shape.reach < gate.min_reach {
        return Some(HandRejection::Shape);
    }
    if established {
        return None;
    }
    let least = if low_light { gate.min_score_dark } else { gate.min_score };
    if score.is_nan() || score < least {
        return Some(HandRejection::Score);
    }
    if let Some(face) = face
        && score < gate.face_score
        && face_share(points, face) >= gate.face_share
    {
        return Some(HandRejection::Face);
    }
    None
}

/// Whether two detections are the same hand found twice.
pub fn same_hand(a: &HandShape, a_points: &[[f32; 3]; 21], b: &HandShape, b_points: &[[f32; 3]; 21], aspect: f32) -> bool {
    let reach = HAND_GATE.duplicate_distance * a.palm.max(b.palm);
    let wrists = (a_points[0][0] - b_points[0][0]).hypot((a_points[0][1] - b_points[0][1]) * aspect);
    let centres = (a.center_x - b.center_x).hypot((a.center_y - b.center_y) * aspect);
    wrists < reach && centres < reach
}

/// Acquire hysteresis of one avatar side: a new hand drives the avatar only
/// after `count` detections in a row over at least `ms`; once shown, it may
/// miss detections (the tracker holds it for a moment) without starting over.
#[derive(Clone, Copy, Debug)]
pub struct HandAcquisition {
    start: f64,
    last: f64,
    count: u32,
    pub acquired: bool,
}

impl Default for HandAcquisition {
    fn default() -> Self {
        Self { start: f64::NEG_INFINITY, last: f64::NEG_INFINITY, count: 0, acquired: false }
    }
}

impl HandAcquisition {
    /// The side's hand was seen at `time` (ms); `max_gap` (ms) is the longest gap still "in a row". Returns whether it is shown.
    pub fn seen(&mut self, time: f64, max_gap: f64, count: u32, ms: f64) -> bool {
        // A NaN gap is not "in a row" either.
        let in_row = time - self.last <= max_gap;
        if !self.acquired && !in_row {
            self.start = time;
            self.count = 0;
        }
        self.count = self.count.saturating_add(1);
        self.last = time;
        if !self.acquired && self.count >= count && time - self.start >= ms {
            self.acquired = true;
        }
        self.acquired
    }

    /// The side had no hand in a detection: a hand still being acquired starts over.
    pub fn missed(&mut self) {
        if self.acquired {
            return;
        }
        self.start = f64::NEG_INFINITY;
        self.last = f64::NEG_INFINITY;
        self.count = 0;
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An open hand (wrist at the bottom, fingers up) of palm size about `size`, wrist at (x, y), in a 4:3 frame.
    pub(crate) fn open_hand(x: f32, y: f32, size: f32) -> [[f32; 3]; 21] {
        let mut points = [[0.0f32; 3]; 21];
        points[0] = [x, y, 0.0];
        // Knuckle x offsets of the thumb .. little finger chains, in palm sizes.
        let spread = [-0.55f32, -0.3, 0.0, 0.25, 0.48];
        for (finger, chain) in FINGER_CHAINS.iter().enumerate() {
            for (joint, &index) in chain.iter().enumerate() {
                let up = if finger == 0 { 0.35 + joint as f32 * 0.22 } else { 0.95 + joint as f32 * 0.28 };
                let out = spread[finger] * (1.0 + joint as f32 * 0.12);
                // y is scaled back by the 4:3 aspect so distances come out in palm sizes.
                points[index] = [x + out * size, y - up * size / 0.75, 0.0];
            }
        }
        points
    }

    fn face() -> FaceRegion {
        FaceRegion { min_x: 0.4, min_y: 0.2, max_x: 0.6, max_y: 0.5, scale: 0.07 }
    }

    #[test]
    fn thresholds_per_light_mode() {
        assert_eq!(hand_confidence(LightMode::Low), HandConfidence { detection: 0.65, presence: 0.7, tracking: 0.55 });
        assert_eq!(hand_confidence(LightMode::High).presence, 0.65);
        assert_eq!(hand_confidence(LightMode::None).detection, 0.55);
    }

    #[test]
    fn a_real_hand_passes() {
        let points = open_hand(0.25, 0.8, 0.1);
        let shape = measure_hand_shape(&points, 0.75, None).unwrap();
        assert!((shape.palm - 0.1).abs() < 0.03, "{shape:?}");
        assert_eq!(judge_hand(&points, Some(&shape), Some(&face()), 0.9, false, false), None);
        assert_eq!(judge_hand(&points, Some(&shape), Some(&face()), 0.7, false, true), None);
        assert_eq!(judge_hand(&points, Some(&shape), None, 0.6, false, false), None);
    }

    #[test]
    fn a_phantom_hand_on_the_face_is_rejected() {
        // A hand-sized "hand" sitting on the face box with an ordinary score: a shadowed face or hair.
        let points = open_hand(0.5, 0.48, 0.08);
        let shape = measure_hand_shape(&points, 0.75, None).unwrap();
        assert!(face_share(&points, &face()) >= 0.6);
        assert_eq!(judge_hand(&points, Some(&shape), Some(&face()), 0.8, false, false), Some(HandRejection::Face));
        // A very sure one may be a real hand in front of the face; one already shown may pass too.
        assert_eq!(judge_hand(&points, Some(&shape), Some(&face()), 0.95, false, false), None);
        assert_eq!(judge_hand(&points, Some(&shape), Some(&face()), 0.6, true, false), None);
        // A low score is not enough for a new hand, least of all in low light.
        let away = open_hand(0.2, 0.8, 0.08);
        let away_shape = measure_hand_shape(&away, 0.75, None).unwrap();
        assert_eq!(judge_hand(&away, Some(&away_shape), Some(&face()), 0.6, false, true), Some(HandRejection::Score));
        assert_eq!(judge_hand(&away, Some(&away_shape), Some(&face()), f32::NAN, false, false), Some(HandRejection::Score));
    }

    #[test]
    fn wrong_sizes_and_shapes_are_rejected() {
        let tiny = open_hand(0.2, 0.8, 0.01);
        assert_eq!(judge_hand(&tiny, measure_hand_shape(&tiny, 0.75, None).as_ref(), None, 0.9, false, false), Some(HandRejection::Size));
        // Huge next to the face (more than 6 eye distances).
        let huge = open_hand(0.2, 0.95, 0.55);
        assert_eq!(judge_hand(&huge, measure_hand_shape(&huge, 0.75, None).as_ref(), Some(&face()), 0.9, false, false), Some(HandRejection::Size));
        // Every point bunched on the wrist: no hand.
        let mut blob = open_hand(0.2, 0.8, 0.1);
        for p in blob.iter_mut().skip(1) {
            *p = [0.2, 0.8, 0.0];
        }
        blob[9] = [0.2, 0.72, 0.0];
        blob[17] = [0.25, 0.79, 0.0];
        assert_eq!(judge_hand(&blob, measure_hand_shape(&blob, 0.75, None).as_ref(), None, 0.9, false, false), Some(HandRejection::Shape));
    }

    #[test]
    fn non_finite_landmarks_are_invalid() {
        let mut points = open_hand(0.2, 0.8, 0.1);
        points[7][1] = f32::NAN;
        assert_eq!(measure_hand_shape(&points, 0.75, None), None);
        assert_eq!(judge_hand(&points, None, None, 0.9, false, false), Some(HandRejection::Invalid));
        let good = open_hand(0.2, 0.8, 0.1);
        let mut world = [[0.0f32; 3]; 21];
        world[3][2] = f32::INFINITY;
        assert_eq!(measure_hand_shape(&good, 0.75, Some(&world)), None);
        assert!(FaceRegion::of_points(&[[0.1, 0.2, 0.0], [f32::NAN, 0.3, 0.0]], 0.07).is_none());
        assert!(FaceRegion::of_points(&[[0.1, 0.2, 0.0], [0.2, 0.3, 0.0]], 0.0).is_none());
    }

    #[test]
    fn duplicates_are_one_hand() {
        let a = open_hand(0.3, 0.8, 0.1);
        let b = open_hand(0.31, 0.805, 0.1);
        let c = open_hand(0.6, 0.8, 0.1);
        let (sa, sb, sc) = (measure_hand_shape(&a, 0.75, None).unwrap(), measure_hand_shape(&b, 0.75, None).unwrap(), measure_hand_shape(&c, 0.75, None).unwrap());
        assert!(same_hand(&sa, &a, &sb, &b, 0.75));
        assert!(!same_hand(&sa, &a, &sc, &c, 0.75));
    }

    #[test]
    fn acquisition_needs_a_steady_hand() {
        let gate = &HAND_GATE;
        let max_gap = (33.3f64 * 1.6).max(33.3 + 40.0);
        // Seen every 33 ms: shown from the frame that is 180 ms after the first (and the 3rd or later).
        let mut steady = HandAcquisition::default();
        let mut shown_at = None;
        for frame in 0..12 {
            let time = 1000.0 + frame as f64 * 33.3;
            if steady.seen(time, max_gap, gate.acquire_count, gate.acquire_ms) && shown_at.is_none() {
                shown_at = Some(time - 1000.0);
            }
        }
        let shown_at = shown_at.unwrap();
        assert!((180.0..215.0).contains(&shown_at), "{shown_at}");
        // Low light waits longer.
        let mut dark = HandAcquisition::default();
        let mut dark_at = None;
        for frame in 0..15 {
            let time = frame as f64 * 33.3;
            if dark.seen(time, max_gap, gate.acquire_count, gate.acquire_ms_dark) && dark_at.is_none() {
                dark_at = Some(time);
            }
        }
        let dark_at = dark_at.unwrap();
        assert!((280.0..315.0).contains(&dark_at), "{dark_at}");
        // Once shown, a missed detection does not take it away.
        steady.missed();
        assert!(steady.acquired);
        steady.reset();
        assert!(!steady.acquired);
    }

    #[test]
    fn a_flickering_detection_is_never_acquired() {
        let gate = &HAND_GATE;
        let max_gap = (33.3f64 * 1.6).max(33.3 + 40.0);
        let mut side = HandAcquisition::default();
        // Seen in two detections, then missed in one, over and over for 3 seconds.
        for frame in 0..90 {
            let time = frame as f64 * 33.3;
            if frame % 3 == 2 {
                side.missed();
            } else {
                assert!(!side.seen(time, max_gap, gate.acquire_count, gate.acquire_ms), "acquired at frame {frame}");
            }
        }
        // Seen only every 3rd detection (gaps longer than max_gap): never in a row.
        let mut sparse = HandAcquisition::default();
        for frame in (0..90).step_by(3) {
            assert!(!sparse.seen(frame as f64 * 33.3, max_gap, gate.acquire_count, gate.acquire_ms));
        }
        assert!(!sparse.seen(f64::NAN, max_gap, gate.acquire_count, gate.acquire_ms));
    }
}
