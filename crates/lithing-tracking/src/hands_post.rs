//! Port of the hand half of src/app/face-tracker.ts: placement relative to
//! the face, side assignment that keeps crossed hands crossed, finger
//! articulation and gestures, One Euro smoothing and the hold time; each
//! detection is checked first (hand_plausibility.rs: shape, size, the face,
//! the score) and a new hand is shown only once it has been seen steadily.

use crate::hand_plausibility::{FaceRegion, HAND_GATE, HandAcquisition, HandRejection, HandShape, judge_hand, measure_hand_shape, same_hand};
use crate::hand_pose::{self, GestureClassifier, HandFeatures, OneEuroFilter};
use crate::types::{ARTICULATION_SIZE, HandDetection, HandGesture, HandPose, Side};

/// The web app's hand tracking trade-off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum HandQuality {
    Performance,
    #[default]
    Balanced,
    Precise,
}

impl HandQuality {
    fn wrist_tuning(self) -> (f64, f64) {
        match self {
            Self::Performance => (0.5, 1.5),
            Self::Balanced => (0.7, 2.0),
            Self::Precise => (1.0, 3.0),
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, rename_all = "camelCase"))]
pub struct HandSettings {
    pub mirror: bool,
    pub quality: HandQuality,
    /// 0 follows the fingers raw, 1 smooths the most (web default 0.5).
    pub finger_smoothing: f32,
    pub low_light: bool,
    pub high_light: bool,
}

impl Default for HandSettings {
    fn default() -> Self {
        Self { mirror: true, quality: HandQuality::Balanced, finger_smoothing: 0.5, low_light: false, high_light: false }
    }
}

const TRACK_MEMORY_MS: f64 = 600.0;
const TRACK_MAX_DISTANCE: f32 = 4.0;
const TRACK_STALE_COST: f32 = 0.5;
const TRACK_STALE_MAX: f32 = 0.6;
const FRESH_TRACK_COST: f32 = 1.1;
const LABEL_WEIGHT: f32 = 1.2;
const TRACKED_LABEL_WEIGHT: f32 = 0.3;
/// A detection this close (eye widths) to where a shown hand is heading continues it.
const ESTABLISHED_DISTANCE: f32 = 2.5;

#[derive(Clone, Copy, Debug)]
struct HandTrack {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    time: f64,
}

impl Default for HandTrack {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, vx: 0.0, vy: 0.0, time: f64::NEG_INFINITY }
    }
}

#[derive(Default, Clone)]
struct SideState {
    fingers: [f32; ARTICULATION_SIZE],
    filter: OneEuroFilter<ARTICULATION_SIZE>,
    classifier: GestureClassifier,
    features: HandFeatures,
    face: OneEuroFilter<2>,
    wrist: OneEuroFilter<2>,
    depth: OneEuroFilter<1>,
    orientation: OneEuroFilter<6>,
    track: HandTrack,
    last_seen: f64,
    smoothed: Option<HandPose>,
    /// Whether this side's hand has proven itself (only then is it shown).
    acquisition: HandAcquisition,
}

impl SideState {
    fn new() -> Self {
        Self { last_seen: f64::NEG_INFINITY, ..Default::default() }
    }
    fn reset_filters(&mut self) {
        self.acquisition.reset();
        self.filter.reset();
        self.classifier.reset();
        self.face.reset();
        self.wrist.reset();
        self.depth.reset();
        self.orientation.reset();
    }
}

/// Whether every number of a hand pose is finite: one NaN would stick in the filters and the avatar's arm for good.
fn finite_pose(pose: &HandPose) -> bool {
    [pose.wrist_x, pose.wrist_y, pose.wrist_depth, pose.face_x, pose.face_y].iter().chain(&pose.direction).chain(&pose.across).all(|v| v.is_finite())
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length < 1e-9 { [0.0, 1.0, 0.0] } else { [v[0] / length, v[1] / length, v[2] / length] }
}

pub struct HandsPost {
    pub settings: HandSettings,
    sides: [SideState; 2],
    label_scores: [f32; 2],
    label_trust: f32,
    /// Hand detections per second (the acquisition's "in a row").
    rate: f32,
    /// Average time between hand detections as they really come (a dim camera delivers
    /// fewer frames than the hand rate asks for), ms, and the last one.
    detection_gap: f64,
    last_detection: f64,
    /// This frame's accepted detections (kept for its capacity).
    scratch: Vec<HandPose>,
    /// The hands getHands() reports: left then right, each held briefly after it was last seen.
    pub visible: Vec<HandPose>,
    /// Why each detection of the last hand frame does not drive the avatar (None: it does).
    pub rejections: [Option<HandRejection>; 2],
}

impl Default for HandsPost {
    fn default() -> Self {
        Self::new(HandSettings::default())
    }
}

impl HandsPost {
    pub fn new(settings: HandSettings) -> Self {
        Self {
            settings,
            sides: [SideState::new(), SideState::new()],
            label_scores: [0.0; 2],
            label_trust: 0.0,
            rate: 30.0,
            detection_gap: 0.0,
            last_detection: f64::NEG_INFINITY,
            scratch: Vec::with_capacity(2),
            visible: Vec::with_capacity(2),
            rejections: [None; 2],
        }
    }

    /// Gestures must hold about 0.1 s at this hand detection rate.
    pub fn set_rate(&mut self, fps: f32) {
        if fps.is_finite() && fps > 0.0 {
            self.rate = fps;
        }
        for side in &mut self.sides {
            side.classifier.set_rate(fps);
        }
    }

    pub fn reset(&mut self) {
        for side in &mut self.sides {
            side.reset_filters();
            side.smoothed = None;
            side.last_seen = f64::NEG_INFINITY;
            side.track = HandTrack::default();
        }
        self.visible.clear();
    }

    /// Turns one hand detection at `time` (ms) into the tracked hands.
    /// `face_scale`/`face_center` come from the face of the same frame;
    /// `face` is the last face box (None when no face was seen lately), to
    /// tell a hand from a face read as one.
    #[allow(clippy::too_many_arguments)]
    pub fn process(&mut self, detections: &[HandDetection], width: u32, height: u32, face_scale: f32, face_center: (f32, f32), face: Option<&FaceRegion>, time: f64) {
        let aspect = if width > 0 { height as f32 / width as f32 } else { 0.75 };
        let low_light = self.settings.low_light;
        let mut hands = std::mem::take(&mut self.scratch);
        hands.clear();
        let mut shapes = [HandShape::default(); 2];
        let mut scores = [0.0f32; 2];
        let mut origin = [0usize; 2];
        self.rejections = [None; 2];
        for (index, detection) in detections.iter().take(2).enumerate() {
            let shape = measure_hand_shape(&detection.landmarks, aspect, Some(&detection.world));
            let hand = if shape.is_some() { self.to_hand_pose(detection, aspect, face_scale, face_center) } else { None };
            let established = hand.as_ref().is_some_and(|hand| self.continues_shown_hand(hand, time));
            let rejection = if hand.is_some() { judge_hand(&detection.landmarks, shape.as_ref(), face, detection.label_score, established, low_light) } else { Some(HandRejection::Invalid) };
            let (Some(hand), Some(shape), None) = (hand, shape, rejection) else {
                self.rejections[index] = Some(rejection.unwrap_or(HandRejection::Invalid));
                continue;
            };
            let slot = hands.len();
            shapes[slot] = shape;
            scores[slot] = detection.label_score;
            origin[slot] = index;
            hands.push(hand);
        }
        // The same hand found twice: keep the surer one.
        if hands.len() == 2 && same_hand(&shapes[0], &detections[origin[0]].landmarks, &shapes[1], &detections[origin[1]].landmarks, aspect) {
            let drop = if scores[0] >= scores[1] { 1 } else { 0 };
            self.rejections[origin[drop]] = Some(HandRejection::Duplicate);
            hands.remove(drop);
            if drop == 0 {
                scores[0] = scores[1];
                origin[0] = origin[1];
            }
        }
        self.label_scores[..hands.len()].copy_from_slice(&scores[..hands.len()]);
        self.assign_sides(&mut hands, time);
        let interval = 1000.0 / self.rate as f64;
        let gap = time - self.last_detection;
        self.last_detection = time;
        if gap > 0.0 && gap < 1000.0 {
            self.detection_gap = if self.detection_gap > 0.0 { self.detection_gap + (gap - self.detection_gap) * 0.2 } else { gap };
        }
        // One missed detection while a hand is being acquired starts it over. Measured from the
        // detections as they really come: a camera at 14 FPS in a dim room gives a 12 FPS hand
        // rate a detection every other frame (~140 ms), past a gap taken from the asked rate
        // alone, and a real hand was never acquired.
        let max_gap = (interval * 1.6).max(interval + 40.0).max(self.detection_gap * 1.8);
        let acquire_ms = if low_light { HAND_GATE.acquire_ms_dark } else { HAND_GATE.acquire_ms };
        let mut present = [false; 2];
        for (slot, hand) in hands.iter_mut().enumerate() {
            let side = hand.handedness.index();
            present[side] = true;
            let state = &mut self.sides[side];
            if !state.acquisition.seen(time, max_gap, HAND_GATE.acquire_count, acquire_ms) {
                self.rejections[origin[slot]] = Some(HandRejection::Acquiring);
            }
            state.last_seen = time;
            self.measure_fingers(hand, time);
            self.smooth_hand(hand, time);
        }
        for (side, state) in self.sides.iter_mut().enumerate() {
            if present[side] || state.acquisition.acquired {
                continue;
            }
            // A hand that never made it to the avatar leaves nothing behind.
            state.acquisition.missed();
            if state.smoothed.take().is_some() {
                state.reset_filters();
            }
        }
        self.scratch = hands;
        self.refresh_visible(time, true);
    }

    /// One detection as a HandPose (side still MediaPipe's guess; assign_sides() has the last word); None when not finite.
    fn to_hand_pose(&self, detection: &HandDetection, aspect: f32, face_scale: f32, face_center: (f32, f32)) -> Option<HandPose> {
        let mirror = self.settings.mirror;
        let landmarks = &detection.landmarks;
        let wrist = landmarks[0];
        let middle = landmarks[9];
        // MediaPipe names hands for a mirrored image; a first guess that assign_sides() decides.
        let handedness = if mirror { detection.label.other() } else { detection.label };
        let world = &detection.world;
        let segment = |from: usize, to: usize| [world[to][0] - world[from][0], world[to][1] - world[from][1], world[to][2] - world[from][2]];
        let mirror_x = if mirror { 1.0 } else { -1.0 };
        let to_body = |v: [f32; 3]| normalize3([v[0] * mirror_x, -v[1], -v[2]]);
        let palm_length = (middle[0] - wrist[0]).hypot((middle[1] - wrist[1]) * aspect);
        let palm_width = (landmarks[5][0] - landmarks[17][0]).hypot((landmarks[5][1] - landmarks[17][1]) * aspect);
        let apparent = palm_length * 0.58 + palm_width * 0.42;
        let wrist_depth = if face_scale > 0.0 { ((apparent / face_scale / 1.4 - 1.15) / 0.85).clamp(-0.55, 1.0) } else { ((apparent - 0.095) / 0.115).clamp(-0.55, 1.0) };
        let face_unit = if face_scale > 0.0 { face_scale } else { 0.09 };
        let face_x = (wrist[0] - face_center.0) / face_unit * mirror_x;
        let face_y = (wrist[1] - face_center.1) * aspect / face_unit;
        let pose = HandPose {
            handedness,
            user_hand: handedness,
            wrist_x: wrist[0],
            wrist_y: wrist[1],
            wrist_depth,
            face_x,
            face_y,
            direction: to_body(segment(0, 9)),
            across: to_body(segment(17, 5)),
            fingers: [0.0; ARTICULATION_SIZE],
            gesture: HandGesture::None,
            gesture_confidence: 0.0,
            landmarks: Some(*world),
        };
        finite_pose(&pose).then_some(pose)
    }

    /// Whether a detection is where a hand already on the avatar was a moment ago.
    fn continues_shown_hand(&self, hand: &HandPose, time: f64) -> bool {
        self.sides.iter().any(|side| {
            let track = &side.track;
            let age = time - track.time;
            if !side.acquisition.acquired || age > TRACK_MEMORY_MS {
                return false;
            }
            let ahead = (age.min(160.0) / 1000.0) as f32;
            (hand.face_x - (track.x + track.vx * ahead)).hypot(hand.face_y - (track.y + track.vy * ahead)) < ESTABLISHED_DISTANCE
        })
    }

    fn assign_sides(&mut self, hands: &mut [HandPose], time: f64) {
        let labels_differ = hands.len() == 2 && hands[0].handedness != hands[1].handedness;
        if hands.len() == 2 {
            self.label_trust = (self.label_trust + if labels_differ { 0.2 } else { -0.2 }).clamp(-1.0, 1.0);
        }
        let use_label = if hands.len() == 1 { self.label_trust >= 0.0 } else { labels_differ };
        let cost = |hands: &[HandPose], index: usize, side: Side| -> f32 {
            let hand = &hands[index];
            let track = &self.sides[side.index()].track;
            let age = time - track.time;
            let tracked = age <= TRACK_MEMORY_MS;
            let mut value;
            if tracked {
                let ahead = (age.min(160.0) / 1000.0) as f32;
                value = (hand.face_x - (track.x + track.vx * ahead)).hypot(hand.face_y - (track.y + track.vy * ahead)).min(TRACK_MAX_DISTANCE);
                value += TRACK_STALE_MAX.min(((age - 70.0).max(0.0) / 100.0) as f32 * TRACK_STALE_COST);
            } else {
                let outward = if side == Side::Left { hand.face_x } else { -hand.face_x };
                value = FRESH_TRACK_COST + (0.6 - outward).max(0.0) * 0.8;
            }
            if use_label && hand.handedness != side {
                value += (if tracked { TRACKED_LABEL_WEIGHT } else { LABEL_WEIGHT }) * self.label_scores[index];
            }
            value
        };
        if hands.len() == 2 {
            let swap = cost(hands, 0, Side::Right) + cost(hands, 1, Side::Left) < cost(hands, 0, Side::Left) + cost(hands, 1, Side::Right);
            hands[0].handedness = if swap { Side::Right } else { Side::Left };
            hands[1].handedness = if swap { Side::Left } else { Side::Right };
        } else if hands.len() == 1 {
            hands[0].handedness = if cost(hands, 0, Side::Right) < cost(hands, 0, Side::Left) { Side::Right } else { Side::Left };
        }
        for hand in hands.iter_mut() {
            hand.user_hand = if self.settings.mirror { hand.handedness } else { hand.handedness.other() };
            let track = &mut self.sides[hand.handedness.index()].track;
            let elapsed = ((time - track.time) / 1000.0) as f32;
            if elapsed > 0.0 && elapsed < 0.3 {
                track.vx += (((hand.face_x - track.x) / elapsed).clamp(-25.0, 25.0) - track.vx) * 0.5;
                track.vy += (((hand.face_y - track.y) / elapsed).clamp(-25.0, 25.0) - track.vy) * 0.5;
            } else {
                track.vx = 0.0;
                track.vy = 0.0;
            }
            track.x = hand.face_x;
            track.y = hand.face_y;
            track.time = time;
        }
    }

    fn measure_fingers(&mut self, hand: &mut HandPose, time: f64) {
        let mirror_x = if self.settings.mirror { 1.0 } else { -1.0 };
        let smoothing = (self.settings.finger_smoothing + if self.settings.low_light { 0.15 } else { 0.0 }).clamp(0.0, 1.0) as f64;
        let state = &mut self.sides[hand.handedness.index()];
        let mut scratch = [0.0f32; ARTICULATION_SIZE];
        // Measured into scratch first: a non-finite angle would stick in the filter for good.
        if let Some(landmarks) = &hand.landmarks
            && hand_pose::measure_hand(landmarks, mirror_x, hand.handedness, &mut scratch, &mut state.features)
            && scratch.iter().all(|v| v.is_finite())
        {
            state.fingers = scratch;
            hand_pose::clamp_articulation(&mut state.fingers);
            state.filter.filter(&mut state.fingers, time, 6.0 - smoothing * 4.8, 0.8 - smoothing * 0.5, 1.2);
            state.classifier.update(&state.features);
        }
        hand.fingers = state.fingers;
        hand.gesture = state.classifier.gesture;
        hand.gesture_confidence = state.classifier.confidence;
    }

    fn smooth_hand(&mut self, hand: &HandPose, time: f64) {
        let (min_cutoff, beta) = self.settings.quality.wrist_tuning();
        let calm = if self.settings.low_light { 0.65 } else if self.settings.high_light { 0.85 } else { 1.0 };
        let min_cutoff = min_cutoff * calm;
        let state = &mut self.sides[hand.handedness.index()];
        let mut face = [hand.face_x, hand.face_y];
        state.face.filter(&mut face, time, min_cutoff, beta, 1.2);
        let mut wrist = [hand.wrist_x, hand.wrist_y];
        state.wrist.filter(&mut wrist, time, min_cutoff, beta * 10.0, 1.2);
        let mut depth = [hand.wrist_depth];
        state.depth.filter(&mut depth, time, min_cutoff * 0.6, beta * 0.5, 1.2);
        let mut orientation = [hand.direction[0], hand.direction[1], hand.direction[2], hand.across[0], hand.across[1], hand.across[2]];
        state.orientation.filter(&mut orientation, time, min_cutoff + 0.4 * calm, beta * 0.6, 1.2);
        state.smoothed = Some(HandPose {
            handedness: hand.handedness,
            user_hand: hand.user_hand,
            wrist_x: wrist[0],
            wrist_y: wrist[1],
            wrist_depth: depth[0],
            face_x: face[0],
            face_y: face[1],
            direction: normalize3([orientation[0], orientation[1], orientation[2]]),
            across: normalize3([orientation[3], orientation[4], orientation[5]]),
            fingers: hand.fingers,
            gesture: hand.gesture,
            gesture_confidence: hand.gesture_confidence,
            landmarks: hand.landmarks,
        });
    }

    /// Drops sides not seen for the hold time; call on every frame (`time` in ms).
    pub fn refresh_visible(&mut self, time: f64, mut changed: bool) {
        let hold = if self.settings.low_light { 600.0 } else { 400.0 };
        for side in &mut self.sides {
            if side.smoothed.is_some() && time - side.last_seen > hold {
                side.smoothed = None;
                side.reset_filters();
                changed = true;
            }
        }
        if changed {
            self.visible.clear();
            self.visible.extend(self.sides.iter().filter(|s| s.acquisition.acquired).filter_map(|s| s.smoothed.clone()));
        }
    }

    /// Finger features of one avatar side (debugging, tests).
    pub fn features(&self, side: Side) -> &HandFeatures {
        &self.sides[side.index()].features
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hand_plausibility::tests::open_hand;

    const FACE: FaceRegion = FaceRegion { min_x: 0.42, min_y: 0.25, max_x: 0.58, max_y: 0.55, scale: 0.1 };

    /// An open hand with its wrist at (x, y), palm about 0.09 of the frame.
    fn detection_at(x: f32, y: f32, label: Side) -> HandDetection {
        let landmarks = open_hand(x, y, 0.1);
        let mut world = [[0.0f32; 3]; 21];
        for (w, p) in world.iter_mut().zip(&landmarks) {
            *w = [(p[0] - x) * 0.8, (p[1] - y) * 0.6, 0.0];
        }
        HandDetection { landmarks, world, label, label_score: 0.9, presence: 1.0, ..Default::default() }
    }

    fn detection(x: f32, label: Side) -> HandDetection {
        detection_at(x, 0.8, label)
    }

    /// Feeds `frames` hand frames 33 ms apart from `*time`; returns how many hands were shown after each.
    fn feed(post: &mut HandsPost, time: &mut f64, frames: usize, detections: &[HandDetection], face: Option<&FaceRegion>) -> Vec<usize> {
        (0..frames)
            .map(|_| {
                post.process(detections, 640, 480, 0.1, (0.5, 0.4), face, *time);
                *time += 33.3;
                post.visible.len()
            })
            .collect()
    }

    #[test]
    fn crossed_hands_keep_their_sides() {
        let mut post = HandsPost::default();
        // Mirrored: the hand on the image right (user's left... avatar's left) starts on the left side.
        let mut time = 0.0;
        // Different heights, so the two never meet as one hand at the midline.
        let (mut a, mut b) = (0.75f32, 0.25f32);
        feed(&mut post, &mut time, 8, &[detection_at(a, 0.6, Side::Left), detection_at(b, 0.85, Side::Right)], None);
        assert_eq!(post.visible.len(), 2);
        let first: Vec<_> = post.visible.iter().map(|h| (h.handedness, h.wrist_x > 0.5)).collect();
        // Move both hands across the midline in small steps; each keeps its side.
        for _ in 0..12 {
            a -= 0.05;
            b += 0.05;
            feed(&mut post, &mut time, 1, &[detection_at(a, 0.6, Side::Left), detection_at(b, 0.85, Side::Right)], None);
        }
        for (side, started_right) in first {
            let hand = post.visible.iter().find(|h| h.handedness == side).unwrap();
            assert_eq!(hand.wrist_x > 0.5, !started_right, "side {side:?} should have crossed");
        }
    }

    #[test]
    fn hands_are_held_then_dropped() {
        let mut post = HandsPost::default();
        let mut time = 0.0;
        feed(&mut post, &mut time, 8, &[detection(0.7, Side::Left)], None);
        assert_eq!(post.visible.len(), 1);
        let last = time - 33.3;
        post.refresh_visible(last + 300.0, false);
        assert_eq!(post.visible.len(), 1);
        post.refresh_visible(last + 500.0, false);
        assert!(post.visible.is_empty());
    }

    #[test]
    fn a_steady_hand_is_shown_after_180_ms_and_280_in_low_light() {
        for (low_light, from) in [(false, 180.0), (true, 280.0)] {
            let mut post = HandsPost::new(HandSettings { low_light, ..Default::default() });
            post.set_rate(30.0);
            let mut time = 0.0;
            let shown = feed(&mut post, &mut time, 15, &[detection(0.25, Side::Right)], Some(&FACE));
            let first = shown.iter().position(|&n| n == 1).expect("never shown") as f64 * 33.3;
            assert!(first >= from && first < from + 34.0, "low light {low_light}: shown at {first} ms");
            assert!(shown[..shown.iter().position(|&n| n == 1).unwrap()].iter().all(|&n| n == 0));
            assert_eq!(post.rejections[0], None);
        }
    }

    #[test]
    fn a_flickering_detection_is_never_shown() {
        let mut post = HandsPost::default();
        let mut time = 0.0;
        for _ in 0..30 {
            assert_eq!(feed(&mut post, &mut time, 2, &[detection(0.25, Side::Right)], None), [0, 0]);
            assert_eq!(post.rejections[0], Some(HandRejection::Acquiring));
            feed(&mut post, &mut time, 1, &[], None);
        }
        assert!(post.visible.is_empty());
    }

    #[test]
    fn a_phantom_hand_on_the_face_is_never_shown() {
        let mut post = HandsPost::new(HandSettings { low_light: true, ..Default::default() });
        let mut time = 0.0;
        // A shadowed face read as a hand: on the face box, an ordinary score, steady for seconds.
        let mut phantom = detection_at(0.5, 0.52, Side::Left);
        phantom.label_score = 0.8;
        let shown = feed(&mut post, &mut time, 90, &[phantom.clone()], Some(&FACE));
        assert!(shown.iter().all(|&n| n == 0));
        assert_eq!(post.rejections[0], Some(HandRejection::Face));
        // Without a face lately the face test cannot apply, but the low light score still does.
        phantom.label_score = 0.6;
        assert!(feed(&mut post, &mut time, 30, &[phantom], None).iter().all(|&n| n == 0));
        assert_eq!(post.rejections[0], Some(HandRejection::Score));
    }

    #[test]
    fn a_shown_hand_may_pass_in_front_of_the_face() {
        let mut post = HandsPost::default();
        let mut time = 0.0;
        let mut x = 0.3f32;
        feed(&mut post, &mut time, 8, &[detection_at(x, 0.5, Side::Right)], Some(&FACE));
        assert_eq!(post.visible.len(), 1);
        // Moving in small steps across the face with a middling score: it is the same hand.
        while x < 0.55 {
            x += 0.02;
            let mut hand = detection_at(x, 0.5, Side::Right);
            hand.label_score = 0.7;
            assert_eq!(feed(&mut post, &mut time, 1, &[hand], Some(&FACE)), [1], "lost at x {x}");
        }
    }

    #[test]
    fn non_finite_detections_are_rejected_and_do_not_poison() {
        let mut post = HandsPost::default();
        let mut time = 0.0;
        feed(&mut post, &mut time, 8, &[detection(0.25, Side::Right)], None);
        assert_eq!(post.visible.len(), 1);
        let mut broken = detection(0.26, Side::Right);
        broken.landmarks[12][0] = f32::NAN;
        let mut broken_world = detection(0.26, Side::Right);
        broken_world.world[3][1] = f32::INFINITY;
        feed(&mut post, &mut time, 1, &[broken, broken_world], None);
        assert_eq!(post.rejections, [Some(HandRejection::Invalid), Some(HandRejection::Invalid)]);
        feed(&mut post, &mut time, 3, &[detection(0.27, Side::Right)], None);
        let hand = &post.visible[0];
        assert!(finite_pose(hand) && hand.fingers.iter().all(|v| v.is_finite()), "{hand:?}");
    }

    #[test]
    fn the_same_hand_found_twice_is_shown_once() {
        let mut post = HandsPost::default();
        let mut time = 0.0;
        let mut twin = detection(0.255, Side::Left);
        twin.label_score = 0.7;
        feed(&mut post, &mut time, 8, &[twin, detection(0.25, Side::Right)], None);
        assert_eq!(post.visible.len(), 1);
        assert_eq!(post.rejections[0], Some(HandRejection::Duplicate));
    }

    /// A dim camera at 14 FPS with hands asked at 12/s: detections every other frame (~143 ms),
    /// longer than the gap the asked rate allows (133 ms). The hand is still acquired.
    #[test]
    fn a_slow_camera_still_acquires_a_steady_hand() {
        let mut post = HandsPost::new(HandSettings { low_light: true, ..Default::default() });
        post.set_rate(12.0);
        let mut time = 0.0;
        let mut shown_at = None;
        for frame in 0..20 {
            post.process(&[detection(0.25, Side::Right)], 640, 480, 0.1, (0.5, 0.4), None, time);
            if shown_at.is_none() && post.visible.len() == 1 {
                shown_at = Some(frame);
            }
            time += 2000.0 / 14.0;
        }
        let frame = shown_at.expect("never acquired");
        assert!(frame <= 3, "acquired only at detection {frame}");
        // A detection now and then is still not "in a row": gaps of a second and more.
        let mut sparse = HandsPost::default();
        let mut time = 0.0;
        for _ in 0..10 {
            sparse.process(&[detection(0.25, Side::Right)], 640, 480, 0.1, (0.5, 0.4), None, time);
            assert!(sparse.visible.is_empty());
            time += 1200.0;
        }
    }
}
