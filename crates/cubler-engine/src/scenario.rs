//! Scripted scenarios: a list of commands with expected results, stored as JSON.
//! They are regression tests that agents can write without touching Rust, and replays
//! that reproduce a bug report exactly (the engine is deterministic).
//!
//! ```json
//! {
//!   "name": "box lands on floor",
//!   "steps": [
//!     { "cmd": "fill", "min": [-4, 0, -4], "max": [4, 0, 4], "block": "stone" },
//!     { "cmd": "spawn_body", "position": [0.5, 5, 0.5], "save_as": "box" },
//!     { "cmd": "step", "ticks": 120 },
//!     { "cmd": "get_body", "body": "$box.body",
//!       "expect": { "state": { "on_ground": true, "position": [0.5, { "$approx": 1.5, "tol": 0.01 }, 0.5] } } }
//!   ]
//! }
//! ```
//!
//! Step keys besides the command's own fields:
//! - `expect`: the result must contain this JSON (objects match as subsets, arrays
//!   element-wise, numbers within 1e-4). Matchers: `{"$approx": x, "tol": t}`,
//!   `{"$gt": x}`, `{"$lt": x}`, `{"$any": true}`.
//! - `expect_error`: `true`, or a substring the error message must contain.
//! - `save_as`: remember the result; later string values `"$name.path.to.field"` are
//!   replaced by that part of it (array indices are numbers in the path).

use crate::{Command, Engine};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scenario {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub steps: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioReport {
    pub name: String,
    pub passed: bool,
    pub steps_run: usize,
    /// Present when a step failed: which one, and why.
    pub failure: Option<String>,
}

/// Runs a scenario on the given engine and stops at the first failing step.
pub fn run(engine: &mut Engine, scenario: &Scenario) -> ScenarioReport {
    let mut saved: Map<String, Value> = Map::new();
    for (i, step) in scenario.steps.iter().enumerate() {
        if let Err(why) = run_step(engine, step, &mut saved) {
            let cmd = step.get("cmd").and_then(Value::as_str).unwrap_or("?");
            return ScenarioReport {
                name: scenario.name.clone(),
                passed: false,
                steps_run: i + 1,
                failure: Some(format!("step {i} ({cmd}): {why}")),
            };
        }
    }
    ScenarioReport {
        name: scenario.name.clone(),
        passed: true,
        steps_run: scenario.steps.len(),
        failure: None,
    }
}

fn run_step(
    engine: &mut Engine,
    step: &Value,
    saved: &mut Map<String, Value>,
) -> Result<(), String> {
    let mut obj = step.as_object().ok_or("step must be an object")?.clone();
    let expect = obj.remove("expect");
    let expect_error = obj.remove("expect_error");
    let save_as = obj.remove("save_as");
    let cmd_value = substitute(Value::Object(obj), saved)?;
    let cmd: Command =
        serde_json::from_value(cmd_value).map_err(|e| format!("invalid command: {e}"))?;
    let result = engine.execute(cmd);
    match (result, expect_error) {
        (Ok(v), None | Some(Value::Bool(false))) => {
            if let Some(exp) = expect {
                matches(&v, &exp, "$")?;
            }
            if let Some(Value::String(name)) = save_as {
                saved.insert(name, v);
            }
            Ok(())
        }
        (Ok(v), Some(_)) => Err(format!("expected an error, got {v}")),
        (Err(e), Some(Value::String(needle))) if e.to_string().contains(&needle) => Ok(()),
        (Err(_), Some(Value::Bool(true))) => Ok(()),
        (Err(e), _) => Err(format!("command failed: {e}")),
    }
}

fn substitute(v: Value, saved: &Map<String, Value>) -> Result<Value, String> {
    Ok(match v {
        Value::String(s) if s.starts_with('$') => {
            let mut parts = s[1..].split('.');
            let root = parts.next().unwrap_or_default();
            let mut cur = saved
                .get(root)
                .ok_or_else(|| format!("unknown reference {s}"))?;
            for p in parts {
                cur = match p.parse::<usize>() {
                    Ok(i) => cur.get(i),
                    Err(_) => cur.get(p),
                }
                .ok_or_else(|| format!("reference {s}: no field '{p}'"))?;
            }
            cur.clone()
        }
        Value::Array(a) => Value::Array(
            a.into_iter()
                .map(|x| substitute(x, saved))
                .collect::<Result<_, _>>()?,
        ),
        Value::Object(o) => Value::Object(
            o.into_iter()
                .map(|(k, x)| Ok((k, substitute(x, saved)?)))
                .collect::<Result<_, String>>()?,
        ),
        other => other,
    })
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// Checks that `actual` contains `expected` (see module docs for the rules).
pub fn matches(actual: &Value, expected: &Value, path: &str) -> Result<(), String> {
    let fail = || Err(format!("at {path}: expected {expected}, got {actual}"));
    match expected {
        Value::Object(e) if e.contains_key("$approx") => {
            let (target, tol) = (
                num(&e["$approx"]).unwrap_or(f64::NAN),
                e.get("tol").and_then(num).unwrap_or(1e-3),
            );
            match num(actual) {
                Some(a) if (a - target).abs() <= tol => Ok(()),
                _ => fail(),
            }
        }
        Value::Object(e) if e.contains_key("$gt") => match (num(actual), num(&e["$gt"])) {
            (Some(a), Some(b)) if a > b => Ok(()),
            _ => fail(),
        },
        Value::Object(e) if e.contains_key("$lt") => match (num(actual), num(&e["$lt"])) {
            (Some(a), Some(b)) if a < b => Ok(()),
            _ => fail(),
        },
        Value::Object(e) if e.contains_key("$any") => Ok(()),
        Value::Object(e) => {
            let Value::Object(a) = actual else {
                return fail();
            };
            for (k, ev) in e {
                let av = a
                    .get(k)
                    .ok_or_else(|| format!("at {path}: missing field '{k}' in {actual}"))?;
                matches(av, ev, &format!("{path}.{k}"))?;
            }
            Ok(())
        }
        Value::Array(e) => {
            let Value::Array(a) = actual else {
                return fail();
            };
            if a.len() != e.len() {
                return fail();
            }
            for (i, (av, ev)) in a.iter().zip(e).enumerate() {
                matches(av, ev, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        Value::Number(_) => match (num(actual), num(expected)) {
            (Some(a), Some(b)) if (a - b).abs() <= 1e-4 => Ok(()),
            _ => fail(),
        },
        _ if actual == expected => Ok(()),
        _ => fail(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matcher_rules() {
        let a = json!({"x": 1.00001, "list": [1, "a"], "extra": true});
        assert!(matches(&a, &json!({"x": 1}), "$").is_ok());
        assert!(matches(&a, &json!({"x": {"$gt": 0.5}}), "$").is_ok());
        assert!(matches(&a, &json!({"list": [1, {"$any": true}]}), "$").is_ok());
        assert!(matches(&a, &json!({"list": [1]}), "$").is_err());
        assert!(matches(&a, &json!({"missing": 1}), "$").is_err());
    }

    #[test]
    fn failing_step_is_reported() {
        let s: Scenario = serde_json::from_value(json!({"name": "t", "steps": [
            {"cmd": "get_block", "pos": [0, 0, 0], "expect": {"block": "stone"}}
        ]}))
        .unwrap();
        let r = run(&mut Engine::headless(), &s);
        assert!(!r.passed);
        assert!(r.failure.unwrap().contains("step 0 (get_block)"));
    }
}
