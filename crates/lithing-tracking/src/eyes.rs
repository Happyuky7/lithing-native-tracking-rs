//! Port of src/app/eye-openness.ts: how closed each eye is, from the eyeBlink
//! blendshape, the lid gap over the eye width (3D) and the lid gap over the
//! iris diameter, each mapped between this user's open and closed level and
//! averaged by weights measured on labelled footage (normal light, a dark
//! room lit by the monitor, glasses). The levels come from the eye
//! calibration, or adapt: the open level follows the usual open eye, the
//! closed level is learnt from blinks. The two eyes are then weighed
//! together (`combine_eyes`): a narrowing explained by the rest of the face
//! (a smile, a raised lip or cheek, a look to the side, a turned head) is
//! discounted, and one eye may close alone only in a clear wink. Keep the
//! two files in step.

/// One cue's open and closed level for one eye, in the cue's own units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CueRange {
    pub open: f32,
    pub closed: f32,
}

/// One eye's calibrated levels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EyeRange {
    pub blink: CueRange,
    pub gap: CueRange,
    pub iris: CueRange,
}

/// The eye calibration (Calibrate eyes in the app): the user's own right and left eye.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct EyeCalibration {
    pub right: EyeRange,
    pub left: EyeRange,
    #[cfg_attr(feature = "serde", serde(default))]
    pub captured_at: f64,
}

/// One eye's raw cues of one face frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeCues {
    /// eyeBlink blendshape score of this eye.
    pub blink: f32,
    /// Lid gap over eye width (3D, aspect-corrected).
    pub gap: f32,
    /// Lid gap over iris diameter (0 without iris points).
    pub iris: f32,
}

/// Per eye, for the debug view and the eye calibration (sent with every face frame).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "camelCase"))]
pub struct EyeDebug {
    pub blink: f32,
    pub gap: f32,
    pub iris: f32,
    /// Geometric openness, 0 closed .. 1 open.
    pub geometry: f32,
    /// Fused closure before the curve.
    pub fused: f32,
    /// The closure sent on (after the curve and the calm filter).
    pub output: f32,
    pub gap_open: f32,
    pub gap_closed: f32,
    pub calibrated: bool,
}

/// Both eyes of the last face frame: the user's right, then left.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EyesDebug {
    pub right: EyeDebug,
    pub left: EyeDebug,
}

struct EyePoints {
    corners: [usize; 2],
    upper: [usize; 3],
    lower: [usize; 3],
    ring: [usize; 4],
}

const EYE_POINTS: [EyePoints; 2] = [
    // The user's right eye (left in the camera image).
    EyePoints { corners: [33, 133], upper: [160, 159, 158], lower: [144, 145, 153], ring: [469, 470, 471, 472] },
    EyePoints { corners: [263, 362], upper: [387, 386, 385], lower: [373, 374, 380], ring: [474, 475, 476, 477] },
];

/// The geometric cues of one eye (0 the user's right, 1 the left); `aspect` is height / width.
/// The blink cue is left at 0 for the caller to fill.
pub fn measure_eye_geometry(points: &[[f32; 3]], eye: usize, aspect: f32) -> EyeCues {
    let spec = &EYE_POINTS[eye];
    let distance = |a: usize, b: usize| {
        let (p, q) = (points[a], points[b]);
        ((p[0] - q[0]).powi(2) + ((p[1] - q[1]) * aspect).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    let width = distance(spec.corners[0], spec.corners[1]).max(1e-4);
    let gap = (0..3).map(|i| distance(spec.upper[i], spec.lower[i])).sum::<f32>() / 3.0;
    let mut cues = EyeCues { blink: 0.0, gap: gap / width, iris: 0.0 };
    if points.len() > spec.ring[3] {
        let flat = |a: usize, b: usize| (points[a][0] - points[b][0]).hypot((points[a][1] - points[b][1]) * aspect);
        let iris = (flat(spec.ring[0], spec.ring[2]) + flat(spec.ring[1], spec.ring[3])) / 2.0;
        let flat_gap = (0..3).map(|i| flat(spec.upper[i], spec.lower[i])).sum::<f32>() / 3.0;
        cues.iris = if iris > 1e-4 { flat_gap / iris } else { 0.0 };
    }
    cues
}

/// Tuning, the same numbers as EYE_TUNING in eye-openness.ts.
pub struct Tuning {
    pub prior: [f32; 3],
    pub initial_span: [f32; 3],
    /// The same in low light mode, where a closed eye's cues barely move.
    pub initial_span_dark: [f32; 3],
    pub min_span: [f32; 3],
    pub weights_plain: [f32; 3],
    pub weights_glasses: [f32; 3],
    pub weights_dark: [f32; 3],
    pub open_quantile: f32,
    pub open_rate: f32,
    pub open_gate: f32,
    /// Way out of a lock when the light drops (see recoverAfter in eye-openness.ts).
    pub recover_after: f32,
    pub recover_time: f32,
    pub closed_attack: f32,
    pub closed_relax: f32,
    pub closed_gate: f32,
    pub calibrated_reach: f32,
    pub curve_dead_zone: f32,
    pub curve_full: f32,
    pub calm_band: f32,
    pub calm_time: f32,
    pub calm_band_dark: f32,
    pub calm_time_dark: f32,
}

// Cue order everywhere: blink, gap, iris.
pub const TUNING: Tuning = Tuning {
    prior: [0.12, 0.27, 0.62],
    initial_span: [0.16, 0.4, 0.4],
    initial_span_dark: [0.2, 0.4, 0.24],
    min_span: [0.14, 0.3, 0.24],
    // Glasses did not hurt the geometric cues more than the blendshape on the
    // labelled footage, so glasses mode keeps the plain weights; in a dark room
    // the iris-scaled gap holds best.
    weights_plain: [1.0, 1.4, 1.0],
    weights_glasses: [1.0, 1.4, 1.0],
    weights_dark: [1.0, 0.7, 1.4],
    open_quantile: 0.8,
    open_rate: 0.5,
    open_gate: 0.25,
    recover_after: 4.0,
    recover_time: 3.0,
    closed_attack: 2.0,
    closed_relax: 0.1,
    closed_gate: 0.8,
    calibrated_reach: 0.6,
    curve_dead_zone: 0.2,
    curve_full: 0.83,
    calm_band: 0.14,
    calm_time: 0.15,
    calm_band_dark: 0.25,
    calm_time_dark: 0.2,
};

/// The "Eye openness" response curve: `sensitivity` 0..1, 0.5 default.
pub fn eye_curve(closure: f32, sensitivity: f32) -> f32 {
    let shift = 0.5 - sensitivity.clamp(0.0, 1.0);
    let dead_zone = (TUNING.curve_dead_zone + shift * 0.16).max(0.02);
    let full = TUNING.curve_full + shift * 0.24;
    ((closure - dead_zone) / (full - dead_zone)).clamp(0.0, 1.0)
}

/// Weighing the two eyes together (`combine_eyes`), the same numbers as
/// EYE_PAIR_TUNING in eye-openness.ts. Fitted on eye diagnostics of a user
/// with glasses: looking at a second monitor and a one-sided smile narrowed
/// one eye's lid gap to 55-90 % of the way to closed while the eye's blink
/// blendshape stayed at 0.3-0.55, and the avatar winked for seconds. Real
/// blinks close both eyes together and are not touched.
pub struct PairTuning {
    /// The expression level over which a narrowed eye is explained by the
    /// face, and how far the geometric closure then falls back to the blendshape.
    pub expression_from: f32,
    pub expression_to: f32,
    pub expression_allowance: f32,
    /// In a dark room a smile lifts the blendshape too: discounted by this much at full expression.
    pub expression_blink_discount: f32,
    /// A wink needs the blendshape closure and the lid gap closure of the closed eye this far...
    pub wink_blink_from: f32,
    pub wink_blink_to: f32,
    pub wink_gap_from: f32,
    pub wink_gap_to: f32,
    /// ...and the other eye this open (below `open_from` fully open, above `open_to` not at all).
    pub open_from: f32,
    pub open_to: f32,
    /// How much of the wink evidence a strong expression vetoes (1 = all of it).
    pub wink_expression_veto: f32,
    /// Difference between the eyes always kept (a slight one-sided squint); the rest needs a wink.
    pub free_difference: f32,
    /// A clear closure: the lid gap closure (geometric) and the blendshape closure this far. A
    /// smile or a look down narrows the lids but never shuts them, so a clear closure lifts the
    /// expression allowance and the wink veto: a real wink raises the cheek on its side (low
    /// light + glasses: blendshape 0.65-0.8, lid gap past its closed level, expression 0.6-0.75).
    pub clear_gap_from: f32,
    pub clear_gap_to: f32,
    pub clear_blink_from: f32,
    pub clear_blink_to: f32,
}

pub const PAIR_TUNING: PairTuning = PairTuning {
    expression_from: 0.15,
    expression_to: 0.45,
    expression_allowance: 0.85,
    expression_blink_discount: 0.35,
    wink_blink_from: 0.7,
    wink_blink_to: 0.95,
    wink_gap_from: 0.65,
    wink_gap_to: 0.9,
    open_from: 0.25,
    open_to: 0.5,
    wink_expression_veto: 0.9,
    free_difference: 0.12,
    clear_gap_from: 0.8,
    clear_gap_to: 0.95,
    clear_blink_from: 0.3,
    clear_blink_to: 0.5,
};

/// 0 below `from`, 1 above `to`, linear in between.
fn ramp(value: f32, from: f32, to: f32) -> f32 {
    ((value - from) / (to - from)).clamp(0.0, 1.0)
}

/// How much the rest of the face explains a narrowed eye, 0..1: a smile, a
/// raised upper lip or cheek (the cheek pushes the lower lid up), the eyes
/// turned to one side or down (looking down lowers both upper lids; a real
/// blink also reads as a look down, but it reaches a clear closure, which
/// lifts the allowance in [`combine_eyes`]), or the head turned (`head_yaw`
/// from the neutral pose).
/// `blend` reads a MediaPipe blendshape by name; both sides are taken, so the
/// result does not depend on which side is which.
pub fn eye_expression_level(blend: impl Fn(&str) -> f32, head_yaw: f32) -> f32 {
    let both = |left: &str, right: &str| blend(left).max(blend(right));
    let smile = both("mouthSmileLeft", "mouthSmileRight");
    let upper_lip = both("mouthUpperUpLeft", "mouthUpperUpRight") * 0.8;
    let cheek = both("cheekSquintLeft", "cheekSquintRight");
    let sideways = ramp(both("eyeLookInLeft", "eyeLookInRight").max(both("eyeLookOutLeft", "eyeLookOutRight")), 0.3, 0.65);
    let down = ramp(blend("eyeLookDownLeft").min(blend("eyeLookDownRight")), 0.35, 0.6);
    let turned = ramp(head_yaw.abs(), 0.08, 0.3);
    let level = smile.max(upper_lip).max(cheek).max(sideways).max(down).max(turned);
    if level.is_finite() { level.clamp(0.0, 1.0) } else { 0.0 }
}

/// One frame of both eyes (index 0 the user's right eye), weighed together by [`combine_eyes`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyePair {
    pub valid: [bool; 2],
    /// Fused closure, 0 open .. 1 closed.
    pub fused: [f32; 2],
    /// The blendshape's closure between its open and closed level.
    pub blink: [f32; 2],
    /// The geometric closure (the two lid gap cues weighted).
    pub gap: [f32; 2],
    /// Closure after the expression allowance and the wink rule.
    pub combined: [f32; 2],
    /// How sure the pair is that this eye winks on its own (0..1).
    pub wink: [f32; 2],
    /// The expression level used (0..1).
    pub expression: f32,
}

/// Weighs the eyes of one frame together into `pair.combined`:
///
/// 1. Expression allowance: while the face explains a narrowed eye (smile,
///    look to the side), the lid gap's closure counts only as far as the
///    blink blendshape agrees with it.
/// 2. Winks: the eyes may differ by `free_difference`; any more of one eye
///    closing on its own needs a wink: that eye's blendshape and lid gap both
///    near their closed level (or a clear closure, which no expression
///    vetoes), the other eye clearly open, and no strong expression
///    otherwise. Otherwise both eyes take the more open one's closure (a
///    blink, which closes both, is not changed).
pub fn combine_eyes(pair: &mut EyePair, expression: f32) {
    let t = &PAIR_TUNING;
    pair.expression = expression;
    let explained = ramp(expression, t.expression_from, t.expression_to);
    let mut clear = [0.0f32; 2];
    for eye in 0..2 {
        clear[eye] = ramp(pair.gap[eye], t.clear_gap_from, t.clear_gap_to) * ramp(pair.blink[eye], t.clear_blink_from, t.clear_blink_to);
        let allowance = explained * t.expression_allowance * (1.0 - clear[eye]);
        let fused = pair.fused[eye];
        let vouched = pair.blink[eye].max(0.0) * (1.0 - t.expression_blink_discount * explained);
        pair.combined[eye] = fused - allowance * (fused - vouched).max(0.0);
        pair.wink[eye] = 0.0;
    }
    if !pair.valid[0] || !pair.valid[1] {
        return;
    }
    let closed = if pair.combined[0] >= pair.combined[1] { 0 } else { 1 };
    let low = pair.combined[1 - closed];
    let difference = pair.combined[closed] - low;
    if difference <= t.free_difference {
        return;
    }
    // A clear closure is wink evidence on its own, and the expression cannot veto it.
    let shut = clear[closed].max(ramp(pair.blink[closed], t.wink_blink_from, t.wink_blink_to) * ramp(pair.gap[closed], t.wink_gap_from, t.wink_gap_to));
    let wink = shut * (1.0 - ramp(low, t.open_from, t.open_to)) * (1.0 - explained * t.wink_expression_veto * (1.0 - clear[closed]));
    pair.wink[closed] = wink;
    pair.combined[closed] = low + t.free_difference + (difference - t.free_difference) * wink;
}

#[derive(Clone, Copy, Debug, Default)]
struct CueState {
    open: f32,
    closed: f32,
    calibrated: bool,
}

#[derive(Clone, Copy, Debug)]
struct EyeState {
    cues: [CueState; 3],
    calm: f32,
    /// Seconds the eye has read not open (leaks away while it reads open).
    shut: f32,
}

impl EyeState {
    fn new(span: [f32; 3]) -> Self {
        let t = &TUNING;
        Self {
            cues: [
                CueState { open: t.prior[0], closed: t.prior[0] + span[0], calibrated: false },
                CueState { open: t.prior[1], closed: t.prior[1] * (1.0 - span[1]), calibrated: false },
                CueState { open: t.prior[2], closed: t.prior[2] * (1.0 - span[2]), calibrated: false },
            ],
            calm: 0.0,
            shut: 0.0,
        }
    }
}

fn closure_of(value: f32, state: &CueState) -> f32 {
    let span = state.closed - state.open;
    if span.abs() < 1e-6 { 0.0 } else { ((value - state.open) / span).clamp(-0.25, 1.25) }
}

/// Moves one cue's levels with this frame (see `adapt` in eye-openness.ts).
fn adapt(state: &mut CueState, value: f32, others: f32, dt: f32, initial_span: f32, min_span: f32, relative: bool, recover: f32) {
    let t = &TUNING;
    let direction = if state.closed > state.open { 1.0 } else { -1.0 };
    let span = (state.closed - state.open).abs();
    if others < t.open_gate {
        let step = t.open_rate * span * dt * if state.calibrated { 0.25 } else { 1.0 };
        let more_open = (state.open - value) * direction > 0.0;
        state.open += direction * if more_open { -step * t.open_quantile } else { step * (1.0 - t.open_quantile) };
    }
    if recover > 0.0 {
        state.open += (value - state.open) * recover;
    }
    let beyond = (value - state.closed) * direction > 0.0;
    if beyond && others > t.closed_gate {
        state.closed += (value - state.closed) * (1.0 - (-t.closed_attack * dt).exp());
    } else if !state.calibrated {
        let relaxed = state.open + direction * if relative { state.open.abs() * initial_span } else { initial_span };
        if (state.closed - relaxed) * direction > 0.0 {
            state.closed += (relaxed - state.closed) * (1.0 - (-t.closed_relax * dt).exp());
        }
    }
    let least = if relative { state.open.abs() * min_span } else { min_span };
    if (state.closed - state.open) * direction < least {
        state.closed = state.open + direction * least;
    }
}

/// The estimator, one per face tracker.
pub struct EyeOpenness {
    eyes: [EyeState; 2],
    calibration: Option<EyeCalibration>,
    pub sensitivity: f32,
    pub glasses: bool,
    pub low_light: bool,
    last_time: f64,
    pub debug: EyesDebug,
    /// The two eyes of the last frame as weighed together (debug; not on the wire).
    pub pair: EyePair,
}

impl Default for EyeOpenness {
    fn default() -> Self {
        Self { eyes: [EyeState::new(TUNING.initial_span); 2], calibration: None, sensitivity: 0.5, glasses: false, low_light: false, last_time: f64::NEG_INFINITY, debug: EyesDebug::default(), pair: EyePair::default() }
    }
}

impl EyeOpenness {
    pub fn calibration(&self) -> Option<&EyeCalibration> {
        self.calibration.as_ref()
    }

    pub fn set_calibration(&mut self, calibration: Option<EyeCalibration>) {
        self.calibration = calibration;
        self.reset();
    }

    fn initial_span(&self) -> [f32; 3] {
        if self.low_light { TUNING.initial_span_dark } else { TUNING.initial_span }
    }

    /// Back to the calibrated (or default) levels, as on a new camera start.
    pub fn reset(&mut self) {
        for eye in 0..2 {
            let mut state = EyeState::new(self.initial_span());
            if let Some(calibration) = &self.calibration {
                let range = if eye == 0 { calibration.right } else { calibration.left };
                for (cue, r) in state.cues.iter_mut().zip([range.blink, range.gap, range.iris]) {
                    // Eyes shut on purpose for the calibration close further than in a blink.
                    *cue = CueState { open: r.open, closed: r.open + (r.closed - r.open) * TUNING.calibrated_reach, calibrated: true };
                }
            }
            self.eyes[eye] = state;
        }
        self.last_time = f64::NEG_INFINITY;
    }

    /// One face frame at `time` (ms) with no expression (see [`Self::update_with`]).
    pub fn update(&mut self, right: EyeCues, left: EyeCues, time: f64) -> (f32, f32) {
        self.update_with(right, left, time, 0.0)
    }

    /// One face frame at `time` (ms): returns the closure of the user's right
    /// and left eye (0 open .. 1 closed) after the curve and the calm filter.
    /// `expression` (0..1, see [`eye_expression_level`]) is how much the rest
    /// of the face explains a narrowed eye; the two eyes are weighed together
    /// ([`combine_eyes`]).
    pub fn update_with(&mut self, right: EyeCues, left: EyeCues, time: f64, expression: f32) -> (f32, f32) {
        let t = &TUNING;
        let first = !self.last_time.is_finite();
        let dt = if first { 1.0 / 30.0 } else { ((time - self.last_time) / 1000.0).clamp(0.001, 0.25) as f32 };
        self.last_time = time;
        let weights = if self.low_light { t.weights_dark } else if self.glasses { t.weights_glasses } else { t.weights_plain };
        let spans = self.initial_span();
        let pair = &mut self.pair;
        for eye in 0..2 {
            let cues = if eye == 0 { right } else { left };
            let state = &mut self.eyes[eye];
            // A broken frame (NaN from a degenerate mesh) must not teach the levels: it would stick for good.
            if !(cues.blink.is_finite() && cues.gap.is_finite() && cues.iris.is_finite()) {
                pair.valid[eye] = false;
                continue;
            }
            pair.valid[eye] = true;
            let has_iris = cues.iris > 0.0;
            let blink_closure = closure_of(cues.blink, &state.cues[0]);
            let gap_closure = closure_of(cues.gap, &state.cues[1]);
            let iris_closure = if has_iris { closure_of(cues.iris, &state.cues[2]) } else { 0.0 };
            let iris_weight = if has_iris { weights[2] } else { 0.0 };
            let fused = ((blink_closure * weights[0] + gap_closure * weights[1] + iris_closure * iris_weight) / (weights[0] + weights[1] + iris_weight)).clamp(0.0, 1.0);
            // Each cue learns from frames the other cues vouch for, so one cue's glitch cannot teach itself.
            let geometric = if has_iris { (gap_closure * weights[1] + iris_closure * weights[2]) / (weights[1] + weights[2]) } else { gap_closure };
            state.shut = if fused < t.open_gate { (state.shut - 2.0 * dt).max(0.0) } else { state.shut + dt };
            let recover = if state.shut > t.recover_after { 1.0 - (-dt / t.recover_time).exp() } else { 0.0 };
            adapt(&mut state.cues[0], cues.blink, geometric, dt, spans[0], t.min_span[0], false, recover);
            adapt(&mut state.cues[1], cues.gap, blink_closure, dt, spans[1], t.min_span[1], true, recover);
            if has_iris {
                adapt(&mut state.cues[2], cues.iris, blink_closure.max(gap_closure), dt, spans[2], t.min_span[2], true, recover);
            }
            pair.fused[eye] = fused;
            pair.blink[eye] = blink_closure;
            pair.gap[eye] = geometric;
        }
        let expression = if expression.is_finite() { expression.clamp(0.0, 1.0) } else { 0.0 };
        combine_eyes(pair, expression);
        let mut out = [0.0f32; 2];
        for eye in 0..2 {
            let cues = if eye == 0 { right } else { left };
            let state = &mut self.eyes[eye];
            if !pair.valid[eye] {
                out[eye] = state.calm;
                continue;
            }
            let gap_closure = closure_of(cues.gap, &state.cues[1]);
            let shaped = eye_curve(pair.combined[eye], self.sensitivity);
            // Calm: a big change (a blink) passes at once, a small one (noise at
            // the half-closed level) is eased in over a few frames.
            let change = shaped - state.calm;
            let (calm_band, calm_time) = if self.low_light { (t.calm_band_dark, t.calm_time_dark) } else { (t.calm_band, t.calm_time) };
            if first || change.abs() >= calm_band {
                state.calm = shaped;
            } else {
                let gain = 1.0 - (-dt / calm_time * (change.abs() / calm_band).max(0.25).powi(2)).exp();
                state.calm += change * gain.min(1.0);
            }
            out[eye] = state.calm;
            let debug = if eye == 0 { &mut self.debug.right } else { &mut self.debug.left };
            *debug = EyeDebug {
                blink: cues.blink,
                gap: cues.gap,
                iris: cues.iris,
                geometry: 1.0 - gap_closure.clamp(0.0, 1.0),
                fused: pair.fused[eye],
                output: state.calm,
                gap_open: state.cues[1].open,
                gap_closed: state.cues[1].closed,
                calibrated: state.cues[1].calibrated,
            };
        }
        (out[0], out[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cues(blink: f32, gap: f32, iris: f32) -> EyeCues {
        EyeCues { blink, gap, iris }
    }

    #[test]
    fn open_eyes_stay_open_and_a_blink_closes() {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        for _ in 0..90 {
            let (r, l) = eyes.update(cues(0.08, 0.29, 0.66), cues(0.08, 0.29, 0.66), time);
            assert!(r < 0.05 && l < 0.05, "open eye droops: {r} {l}");
            time += 33.3;
        }
        let mut closed = 0.0f32;
        for _ in 0..4 {
            closed = eyes.update(cues(0.62, 0.05, 0.1), cues(0.62, 0.05, 0.1), time).0;
            time += 33.3;
        }
        assert!(closed > 0.95, "blink closes {closed}");
    }

    #[test]
    fn half_closed_is_in_between() {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        for _ in 0..60 {
            eyes.update(cues(0.08, 0.29, 0.66), cues(0.08, 0.29, 0.66), time);
            time += 33.3;
        }
        // A few blinks, a few seconds apart, teach the closed level.
        for _ in 0..4 {
            for _ in 0..5 {
                eyes.update(cues(0.62, 0.05, 0.1), cues(0.62, 0.05, 0.1), time);
                time += 33.3;
            }
            for _ in 0..60 {
                eyes.update(cues(0.08, 0.29, 0.66), cues(0.08, 0.29, 0.66), time);
                time += 33.3;
            }
        }
        let mut half = (0.0, 0.0);
        for _ in 0..30 {
            half = eyes.update(cues(0.3, 0.17, 0.4), cues(0.3, 0.17, 0.4), time);
            time += 33.3;
        }
        assert!(half.0 > 0.2 && half.0 < 0.85, "half-closed eye: {}", half.0);
    }

    #[test]
    fn calibration_sets_the_levels() {
        let range = EyeRange { blink: CueRange { open: 0.06, closed: 0.3 }, gap: CueRange { open: 0.28, closed: 0.19 }, iris: CueRange { open: 0.7, closed: 0.52 } };
        let mut eyes = EyeOpenness::default();
        eyes.set_calibration(Some(EyeCalibration { right: range, left: range, captured_at: 0.0 }));
        // A dark room's shallow blink reads as closed with this user's levels.
        let (r, _) = eyes.update(cues(0.3, 0.19, 0.52), cues(0.3, 0.19, 0.52), 0.0);
        assert!(r > 0.95, "{r}");
        assert!(eyes.debug.right.calibrated);
    }

    #[test]
    fn eyes_are_independent() {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        let mut wink = (0.0, 0.0);
        for _ in 0..40 {
            wink = eyes.update(cues(0.08, 0.29, 0.66), cues(0.65, 0.04, 0.08), time);
            time += 33.3;
        }
        assert!(wink.0 < 0.05 && wink.1 > 0.95, "wink {wink:?}");
    }

    #[test]
    fn a_darker_room_does_not_lock_the_eyes_shut() {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        for _ in 0..90 {
            eyes.update(cues(0.08, 0.29, 0.66), cues(0.08, 0.29, 0.66), time);
            time += 33.3;
        }
        // The light drops: the same open eye now reads a little closed on every cue.
        let dark = cues(0.22, 0.2, 0.47);
        let mut out = (0.0, 0.0);
        for _ in 0..(15 * 30) {
            out = eyes.update(dark, dark, time);
            time += 33.3;
        }
        assert!(out.0 < 0.1 && out.1 < 0.1, "eyes still shut in the dark: {out:?}");
        // And a blink still closes in the dark.
        let mut closed = 0.0f32;
        for _ in 0..5 {
            closed = eyes.update(cues(0.5, 0.06, 0.12), cues(0.5, 0.06, 0.12), time).0;
            time += 33.3;
        }
        assert!(closed > 0.9, "blink in the dark: {closed}");
    }

    #[test]
    fn eyes_closed_for_a_few_seconds_stay_closed() {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        for _ in 0..90 {
            eyes.update(cues(0.08, 0.29, 0.66), cues(0.08, 0.29, 0.66), time);
            time += 33.3;
        }
        let mut closed = 0.0f32;
        for _ in 0..(4 * 30) {
            closed = eyes.update(cues(0.62, 0.05, 0.1), cues(0.62, 0.05, 0.1), time).0;
            time += 33.3;
        }
        assert!(closed > 0.95, "held close: {closed}");
    }

    const OPEN: EyeCues = EyeCues { blink: 0.08, gap: 0.29, iris: 0.66 };
    const SHUT: EyeCues = EyeCues { blink: 0.62, gap: 0.05, iris: 0.1 };

    /// Three seconds of open eyes and a few blinks, so the levels are learnt as in use.
    fn settled() -> (EyeOpenness, f64) {
        let mut eyes = EyeOpenness::default();
        let mut time = 0.0;
        for _ in 0..90 {
            eyes.update(OPEN, OPEN, time);
            time += 33.3;
        }
        for _ in 0..4 {
            for _ in 0..5 {
                eyes.update(SHUT, SHUT, time);
                time += 33.3;
            }
            for _ in 0..60 {
                eyes.update(OPEN, OPEN, time);
                time += 33.3;
            }
        }
        (eyes, time)
    }

    fn run(eyes: &mut EyeOpenness, time: &mut f64, frames: usize, right: EyeCues, left: EyeCues, expression: f32) -> (f32, f32) {
        let mut out = (0.0, 0.0);
        for _ in 0..frames {
            out = eyes.update_with(right, left, *time, expression);
            *time += 33.3;
        }
        out
    }

    #[test]
    fn expression_level_reads_both_sides_and_the_head() {
        let none = |_: &str| 0.0;
        assert_eq!(eye_expression_level(none, 0.0), 0.0);
        assert!((eye_expression_level(|n| if n == "mouthSmileRight" { 0.6 } else { 0.0 }, 0.0) - 0.6).abs() < 1e-6);
        assert!((eye_expression_level(|n| if n == "mouthUpperUpLeft" { 0.5 } else { 0.0 }, 0.0) - 0.4).abs() < 1e-6);
        assert_eq!(eye_expression_level(|n| if n == "eyeLookOutLeft" { 0.7 } else { 0.0 }, 0.0), 1.0);
        assert_eq!(eye_expression_level(none, -0.3), 1.0);
        // Looking down counts when both eyes look down (the smaller of the two).
        assert_eq!(eye_expression_level(|n| if n.starts_with("eyeLookDown") { 0.6 } else { 0.0 }, 0.0), 1.0);
        assert_eq!(eye_expression_level(|n| if n == "eyeLookDownLeft" { 0.6 } else { 0.0 }, 0.0), 0.0);
        assert_eq!(eye_expression_level(none, 0.05), 0.0);
        assert_eq!(eye_expression_level(|_| f32::NAN, f32::NAN), 0.0);
    }

    /// The reported bug: a one-sided smile (or a look at a second monitor) narrows one
    /// eye's lid gap most of the way to closed while its blendshape rises only half way.
    #[test]
    fn one_eye_narrowed_by_a_smile_stays_open() {
        // As in the diagnostics: lid gap about 70 % of the way to closed, blendshape under half way.
        let narrowed = cues(0.22, 0.17, 0.42);
        let slightly = cues(0.15, 0.25, 0.58);
        // Weighed with the other eye (and the smile) it stays open, on either side.
        for expression in [0.7, 0.0] {
            let (mut eyes, mut time) = settled();
            let (r, l) = run(&mut eyes, &mut time, 45, narrowed, slightly, expression);
            assert!(r < 0.3 && l < 0.2, "smile {expression}: right {r} left {l}");
            // Judged on its own (before the pair rule) this eye reads more than half closed.
            let alone = eye_curve(eyes.pair.fused[0], 0.5);
            assert!(alone > 0.5, "the narrowed eye alone reads {alone}");
            assert!(eyes.pair.wink[0] < 0.5, "not a wink: {:?}", eyes.pair);
            let (mut eyes, mut time) = settled();
            let (r, l) = run(&mut eyes, &mut time, 45, slightly, narrowed, expression);
            assert!(r < 0.2 && l < 0.3, "smile {expression}, other side: right {r} left {l}");
        }
    }

    #[test]
    fn a_clear_wink_still_closes_one_eye() {
        let (mut eyes, mut time) = settled();
        let (r, l) = run(&mut eyes, &mut time, 20, OPEN, SHUT, 0.0);
        assert!(r < 0.05 && l > 0.95, "wink {r} {l}");
        assert!(eyes.pair.wink[1] > 0.9);
        let (r, l) = run(&mut eyes, &mut time, 20, SHUT, OPEN, 0.0);
        assert!(r > 0.95 && l < 0.05, "other wink {r} {l}");
    }

    #[test]
    fn a_blink_during_a_smile_closes_both_eyes() {
        let (mut eyes, mut time) = settled();
        let (r, l) = run(&mut eyes, &mut time, 30, cues(0.12, 0.26, 0.6), cues(0.12, 0.26, 0.6), 0.8);
        assert!(r < 0.1 && l < 0.1, "smiling, open: {r} {l}");
        let (r, l) = run(&mut eyes, &mut time, 4, SHUT, SHUT, 0.8);
        assert!(r > 0.95 && l > 0.95, "blink while smiling: {r} {l}");
    }

    #[test]
    fn a_broken_frame_does_not_poison_the_levels() {
        let (mut eyes, mut time) = settled();
        let before = run(&mut eyes, &mut time, 1, OPEN, OPEN, 0.0);
        let nan = cues(f32::NAN, 0.29, 0.66);
        let held = eyes.update_with(nan, cues(0.08, f32::INFINITY, 0.66), time, f32::NAN);
        time += 33.3;
        assert_eq!(held, before);
        assert!(!eyes.pair.valid[0] && !eyes.pair.valid[1]);
        let (r, l) = run(&mut eyes, &mut time, 5, OPEN, OPEN, f32::NAN);
        assert!(r.is_finite() && l.is_finite() && r < 0.05 && l < 0.05, "{r} {l}");
        let (r, l) = run(&mut eyes, &mut time, 4, SHUT, SHUT, 0.0);
        assert!(r > 0.95 && l > 0.95, "blink after a broken frame: {r} {l}");
        // One eye broken: the other one still follows on its own.
        let (r, l) = run(&mut eyes, &mut time, 10, OPEN, nan, 0.0);
        assert!(r < 0.05 && l.is_finite(), "{r} {l}");
    }

    /// A pair frame with both eyes valid: (fused, blink closure, gap closure) per eye.
    fn pair_of(right: (f32, f32, f32), left: (f32, f32, f32)) -> EyePair {
        EyePair { valid: [true, true], fused: [right.0, left.0], blink: [right.1, left.1], gap: [right.2, left.2], ..Default::default() }
    }

    /// A real wink raises the cheek on its side (expression 0.6-0.75): a clear closure is not vetoed.
    #[test]
    fn a_wink_with_a_raised_cheek_closes() {
        let mut pair = pair_of((0.05, 0.0, 0.05), (0.95, 0.6, 1.05));
        combine_eyes(&mut pair, 0.7);
        assert!(pair.wink[1] > 0.95, "{pair:?}");
        assert!(eye_curve(pair.combined[1], 0.5) > 0.9 && eye_curve(pair.combined[0], 0.5) < 0.05, "{pair:?}");
        // Through the whole estimator: a wink while smiling with that cheek.
        let (mut eyes, mut time) = settled();
        let (r, l) = run(&mut eyes, &mut time, 20, OPEN, cues(0.4, 0.04, 0.08), 0.7);
        assert!(r < 0.05 && l > 0.9, "wink with a raised cheek: {r} {l}");
    }

    /// Looking down lowers both upper lids half way; the blendshape barely moves.
    #[test]
    fn looking_down_stays_mostly_open() {
        let down = |n: &str| if n.starts_with("eyeLookDown") { 0.6 } else { 0.0 };
        let expression = eye_expression_level(down, 0.0);
        let mut pair = pair_of((0.6, 0.3, 0.7), (0.6, 0.3, 0.7));
        combine_eyes(&mut pair, expression);
        for eye in 0..2 {
            assert!(eye_curve(pair.combined[eye], 0.5) < 0.35, "eye {eye}: {pair:?}");
        }
        // Without the look-down term the same frame closed both eyes most of the way.
        let mut plain = pair_of((0.6, 0.3, 0.7), (0.6, 0.3, 0.7));
        combine_eyes(&mut plain, 0.0);
        assert!(eye_curve(plain.combined[0], 0.5) > 0.6, "{plain:?}");
    }
}
