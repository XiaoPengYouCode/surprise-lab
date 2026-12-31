//! Differentiable SE(3) geometry, forward kinematics, pattern matching, and domain-randomization utilities.

pub mod geometry;
pub mod randomization;

pub use geometry::{
    BodyPoseKinematics, ChainStep, Kinematics, angle_squared, cat, columns, conjugate, cross,
    detach_keep_device, gravity, match_device, match_device_int, multiply, part, rotate, unit_root,
    yaw,
};
pub use randomization::{PhysicsDrBatch, Randomization, sensor_noise};

enum PatToken {
    Star,
    Any,
    Literal(char),
}

fn tokenize_pattern(pattern: &str) -> Vec<PatToken> {
    let chars: Vec<char> = pattern.chars().flat_map(char::to_lowercase).collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let token = match (chars[i], chars.get(i + 1).copied()) {
            ('.', Some('*')) => {
                i += 2;
                PatToken::Star
            }
            ('*', _) => {
                i += 1;
                PatToken::Star
            }
            ('?', _) => {
                i += 1;
                PatToken::Any
            }
            (c, _) => {
                i += 1;
                PatToken::Literal(c)
            }
        };
        if matches!(token, PatToken::Star) && matches!(tokens.last(), Some(PatToken::Star)) {
            continue;
        }
        tokens.push(token);
    }
    tokens
}

fn matches_tokens(tokens: &[PatToken], text: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        match tokens.get(pi) {
            Some(PatToken::Any) => {
                pi += 1;
                ti += 1;
            }
            Some(PatToken::Literal(c)) if *c == text[ti] => {
                pi += 1;
                ti += 1;
            }
            Some(PatToken::Star) => {
                star_pi = Some(pi);
                star_ti = ti;
                pi += 1;
            }
            _ => {
                if let Some(sp) = star_pi {
                    pi = sp + 1;
                    star_ti += 1;
                    ti = star_ti;
                } else {
                    return false;
                }
            }
        }
    }

    while matches!(tokens.get(pi), Some(PatToken::Star)) {
        pi += 1;
    }
    pi == tokens.len()
}

/// Case-insensitive glob/regex-style pattern matching for joint and body names.
///
/// Supported wildcards:
/// - `*` and `.*` both match any sequence of zero or more characters (so Isaac Lab regex
///   patterns such as `".*_hip.*"` and `".*"` work identically to `"*_hip*"` and `"*"`).
/// - `?` matches any single character.
/// - Patterns without `*` or `?` match exact names case-insensitively (e.g.
///   `"left_hip_pitch_joint"` matches only `"left_hip_pitch_joint"`).
#[must_use]
pub fn matches_name_pattern(pattern: &str, target: &str) -> bool {
    let tokens = tokenize_pattern(pattern);
    let text: Vec<char> = target.chars().flat_map(char::to_lowercase).collect();
    matches_tokens(&tokens, &text)
}
