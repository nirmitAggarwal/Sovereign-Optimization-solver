//! LP (Gurobi/CPLEX) format parser.
//!
//! Parses the LP format used by Gurobi, CPLEX, and other solvers.
//! The format looks like:
//!
//! ```text
//! minimize
//!   -2 x1 - 3 x2
//! subject to
//!   c1: x1 + x2 <= 4
//!   c2: x1 + 0.5 x2 <= 6
//! bounds
//!   0 <= x1 <= 10
//!   0 <= x2 <= 10
//! binaries
//!   y1 y2
//! end
//! ```

use sovereign_core::{
    Constraint, ConstraintSense, Model, OptimizationSense, SolverError, SolverResult,
    Variable,
};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Parse an LP file into a Model.
pub fn parse_lp(path: impl AsRef<Path>) -> SolverResult<Model> {
    let file = fs::File::open(path.as_ref()).map_err(SolverError::Io)?;
    let reader = BufReader::new(file);
    parse_lp_reader(reader)
}

/// Parse LP format from a reader.
pub fn parse_lp_reader(reader: impl BufRead) -> SolverResult<Model> {
    let mut lines: Vec<String> = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(SolverError::Io)?;
        lines.push(line);
    }
    parse_lp_lines(&lines)
}

/// Parse LP from pre-read lines.
fn parse_lp_lines(lines: &[String]) -> SolverResult<Model> {
    let mut section = LpSection::None;
    let mut sense = OptimizationSense::Minimize;
    let mut objective_coeffs: Vec<(String, f64)> = Vec::new();
    let mut constraints: Vec<(String, Vec<(String, f64)>, ConstraintSense, f64)> = Vec::new();
    let mut bounds: Vec<(String, Option<f64>, Option<f64>)> = Vec::new();
    let mut binaries: Vec<String> = Vec::new();
    let mut current_constraint_name = String::new();
    let mut current_constraint_coeffs: Vec<(String, f64)> = Vec::new();
    let mut current_constraint_sense = ConstraintSense::LessEqual;
    let mut current_constraint_rhs = 0.0;

    for (_line_num, line) in lines.iter().enumerate() {
        let trimmed = line.trim();

        // Skip empty lines and comments
        if trimmed.is_empty() || trimmed.starts_with('\\') {
            continue;
        }

        // Check for section keywords
        let lower = trimmed.to_lowercase();
        if lower.starts_with("minimize") || lower.starts_with("min") || lower.starts_with("minim") {
            section = LpSection::Objective;
            sense = OptimizationSense::Minimize;
            continue;
        }
        if lower.starts_with("maximize") || lower.starts_with("max") || lower.starts_with("maxim") {
            section = LpSection::Objective;
            sense = OptimizationSense::Maximize;
            continue;
        }
        if lower.starts_with("subject to") || lower.starts_with("such that") || lower == "st" || lower == "s.t." {
            section = LpSection::Constraints;
            continue;
        }
        if lower.starts_with("bounds") || lower.starts_with("bound") {
            section = LpSection::Bounds;
            continue;
        }
        if lower.starts_with("binary") || lower.starts_with("binaries") || lower.starts_with("bin") {
            section = LpSection::Binaries;
            continue;
        }
        if lower.starts_with("general") || lower.starts_with("generals") || lower.starts_with("gen") {
            section = LpSection::Integers;
            continue;
        }
        if lower == "end" {
            break;
        }

        match section {
            LpSection::Objective => {
                // Parse objective coefficients
                let tokens = tokenize_objective(trimmed);
                for (name, coeff) in tokens {
                    objective_coeffs.push((name, coeff));
                }
            }
            LpSection::Constraints => {
                // Check if this line starts a new constraint
                if trimmed.contains(':') {
                    // Save previous constraint if any
                    if !current_constraint_name.is_empty() {
                        constraints.push((
                            current_constraint_name.clone(),
                            current_constraint_coeffs.clone(),
                            current_constraint_sense,
                            current_constraint_rhs,
                        ));
                    }

                    // Parse new constraint: "name: expression sense rhs"
                    let parts: Vec<&str> = trimmed.splitn(2, ':').collect();
                    current_constraint_name = parts[0].trim().to_string();
                    let expr = parts[1].trim();

                    // Parse the expression
                    let (coeffs, sense, rhs) = parse_constraint_expr(expr)?;
                    current_constraint_coeffs = coeffs;
                    current_constraint_sense = sense;
                    current_constraint_rhs = rhs;
                } else {
                    // Continuation of previous constraint (rare but possible)
                    let (coeffs, sense, rhs) = parse_constraint_expr(trimmed)?;
                    current_constraint_coeffs.extend(coeffs);
                    if sense != ConstraintSense::LessEqual {
                        current_constraint_sense = sense;
                    }
                    current_constraint_rhs = rhs;
                }
            }
            LpSection::Bounds => {
                // Parse bounds: "0 <= x1 <= 10" or "x1 free" or "x1 = 5"
                if let Some(bound) = parse_bound_line(trimmed) {
                    bounds.push(bound);
                }
            }
            LpSection::Binaries => {
                // Parse binary variable names
                for token in trimmed.split_whitespace() {
                    let name = token.trim_matches(';').to_string();
                    if !name.is_empty() && name != "binary" && name != "binaries" {
                        binaries.push(name);
                    }
                }
            }
            LpSection::Integers => {
                // Parse integer variable names (same format as binaries)
                for token in trimmed.split_whitespace() {
                    let name = token.trim_matches(';').to_string();
                    if !name.is_empty() && name != "general" && name != "generals" {
                        binaries.push(name); // Treat as integer for now
                    }
                }
            }
            LpSection::None => {}
        }
    }

    // Save last constraint
    if !current_constraint_name.is_empty() {
        constraints.push((
            current_constraint_name,
            current_constraint_coeffs,
            current_constraint_sense,
            current_constraint_rhs,
        ));
    }

    // Build model
    build_model(sense, &objective_coeffs, &constraints, &bounds, &binaries)
}

/// Tokenize an objective line.
fn tokenize_objective(line: &str) -> Vec<(String, f64)> {
    let mut result = Vec::new();
    let tokens: Vec<&str> = line.split_whitespace().collect();

    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i].trim_matches(';');

        // Try to parse as coefficient
        if let Ok(coeff) = token.parse::<f64>() {
            // Next token should be variable name
            if i + 1 < tokens.len() {
                let var_name = tokens[i + 1].trim_matches(';').to_string();
                result.push((var_name, coeff));
                i += 2;
            } else {
                i += 1;
            }
            } else if token.starts_with('-') || token.starts_with('+') {
            // Sign + coefficient or sign + variable
            let sign_neg = token.starts_with('-');
            if token.len() > 1 {
                // Sign attached to number, e.g. "-2" or "+3"
                if let Ok(coeff) = token[1..].parse::<f64>() {
                    if i + 1 < tokens.len() {
                        let var_name = tokens[i + 1].trim_matches(';').to_string();
                        let actual_coeff = if sign_neg { -coeff } else { coeff };
                        result.push((var_name, actual_coeff));
                        i += 2;
                    } else {
                        i += 1;
                    }
                } else {
                    // Sign attached to variable name, e.g. "-x1"
                    let var_name = token[1..].trim_matches(';').to_string();
                    let coeff = if sign_neg { -1.0 } else { 1.0 };
                    result.push((var_name, coeff));
                    i += 1;
                }
            } else {
                // Standalone sign operator: combine with next token
                if i + 1 < tokens.len() {
                    let next = tokens[i + 1].trim_matches(';');
                    if let Ok(coeff) = next.parse::<f64>() {
                        // sign + number: look for variable after that
                        let actual_coeff = if sign_neg { -coeff } else { coeff };
                        if i + 2 < tokens.len() {
                            let var_name = tokens[i + 2].trim_matches(';').to_string();
                            result.push((var_name, actual_coeff));
                            i += 3;
                        } else {
                            i += 2;
                        }
                    } else {
                        // sign + variable name
                        let var_name = next.to_string();
                        let coeff = if sign_neg { -1.0 } else { 1.0 };
                        result.push((var_name, coeff));
                        i += 2;
                    }
                } else {
                    i += 1;
                }
            }
        } else {
            // Variable name (coefficient = 1)
            let var_name = token.to_string();
            result.push((var_name, 1.0));
            i += 1;
        }
    }

    result
}

/// Parse a constraint expression.
fn parse_constraint_expr(expr: &str) -> SolverResult<(Vec<(String, f64)>, ConstraintSense, f64)> {
    let mut coeffs = Vec::new();

    // Find the sense operator
    let sense_pos = find_sense_operator(expr)?;

    let lhs = expr[..sense_pos].trim();
    let rest = expr[sense_pos..].trim();

    // Parse sense and RHS
    let sense;
    let rhs;
    if rest.starts_with("<=") || rest.starts_with("≤") {
        sense = ConstraintSense::LessEqual;
        rhs = rest[2..].trim().parse::<f64>().map_err(|_| SolverError::ParseError {
            line: 0,
            message: format!("Cannot parse RHS: {}", rest),
        })?;
    } else if rest.starts_with(">=") || rest.starts_with("≥") {
        sense = ConstraintSense::GreaterEqual;
        rhs = rest[2..].trim().parse::<f64>().map_err(|_| SolverError::ParseError {
            line: 0,
            message: format!("Cannot parse RHS: {}", rest),
        })?;
    } else if rest.starts_with('=') {
        sense = ConstraintSense::Equal;
        rhs = rest[1..].trim().parse::<f64>().map_err(|_| SolverError::ParseError {
            line: 0,
            message: format!("Cannot parse RHS: {}", rest),
        })?;
    } else {
        return Err(SolverError::ParseError {
            line: 0,
            message: format!("Cannot find constraint sense in: {}", expr),
        });
    }

    // Parse LHS coefficients
    let tokens: Vec<&str> = lhs.split_whitespace().collect();
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i];

        if let Ok(coeff) = token.parse::<f64>() {
            if i + 1 < tokens.len() {
                let var_name = tokens[i + 1].to_string();
                coeffs.push((var_name, coeff));
                i += 2;
            } else {
                i += 1;
            }
        } else if token.starts_with('-') || token.starts_with('+') {
            let sign_neg = token.starts_with('-');
            if token.len() > 1 {
                // Sign attached to number or variable, e.g. "-2" or "-x1"
                if let Ok(coeff) = token[1..].parse::<f64>() {
                    if i + 1 < tokens.len() {
                        let var_name = tokens[i + 1].to_string();
                        let actual_coeff = if sign_neg { -coeff } else { coeff };
                        coeffs.push((var_name, actual_coeff));
                        i += 2;
                    } else {
                        i += 1;
                    }
                } else {
                    let var_name = token[1..].to_string();
                    let coeff = if sign_neg { -1.0 } else { 1.0 };
                    coeffs.push((var_name, coeff));
                    i += 1;
                }
            } else {
                // Standalone sign operator: combine with next token
                if i + 1 < tokens.len() {
                    let next = tokens[i + 1];
                    if let Ok(coeff) = next.parse::<f64>() {
                        // sign + number: look for variable after that
                        let actual_coeff = if sign_neg { -coeff } else { coeff };
                        if i + 2 < tokens.len() {
                            let var_name = tokens[i + 2].to_string();
                            coeffs.push((var_name, actual_coeff));
                            i += 3;
                        } else {
                            i += 2;
                        }
                    } else {
                        // sign + variable name
                        let var_name = next.to_string();
                        let coeff = if sign_neg { -1.0 } else { 1.0 };
                        coeffs.push((var_name, coeff));
                        i += 2;
                    }
                } else {
                    i += 1;
                }
            }
        } else {
            coeffs.push((token.to_string(), 1.0));
            i += 1;
        }
    }

    Ok((coeffs, sense, rhs))
}

/// Find the position of the sense operator (<=, >=, =) in an expression.
fn find_sense_operator(expr: &str) -> SolverResult<usize> {
    // Look for <=, >=, or = (but not ==)
    let chars: Vec<char> = expr.chars().collect();
    for i in 0..chars.len() {
        if chars[i] == '<' && i + 1 < chars.len() && chars[i + 1] == '=' {
            return Ok(i);
        }
        if chars[i] == '>' && i + 1 < chars.len() && chars[i + 1] == '=' {
            return Ok(i);
        }
        if chars[i] == '≤' || chars[i] == '≥' {
            return Ok(i);
        }
        if chars[i] == '=' && (i == 0 || chars[i - 1] != '<') && (i == 0 || chars[i - 1] != '>') {
            // This is a standalone = (not <= or >=)
            // But we need to make sure it's not part of ==
            if i + 1 < chars.len() && chars[i + 1] == '=' {
                continue; // Skip ==
            }
            return Ok(i);
        }
    }

    Err(SolverError::ParseError {
        line: 0,
        message: format!("No sense operator found in: {}", expr),
    })
}

/// Parse a bound line.
fn parse_bound_line(line: &str) -> Option<(String, Option<f64>, Option<f64>)> {
    let line = line.trim().trim_end_matches(';');

    // "x free"
    if line.ends_with("free") {
        let var_name = line.trim_end_matches("free").trim().to_string();
        return Some((var_name, None, None));
    }

    // "x = 5"
    if let Some(_pos) = line.find('=') {
        let parts: Vec<&str> = line.splitn(2, '=').collect();
        if parts.len() == 2 {
            let var_name = parts[0].trim().to_string();
            if let Ok(val) = parts[1].trim().parse::<f64>() {
                return Some((var_name, Some(val), Some(val)));
            }
        }
    }

    // "0 <= x <= 10" or "x <= 10" or "x >= 0"
    if let Some(pos) = line.find("<=") {
        let left = line[..pos].trim();
        let right = line[pos + 2..].trim();

        // Check if it's a range: "0 <= x <= 10"
        if let Some(inner_pos) = right.find("<=") {
            let var_name = right[..inner_pos].trim().to_string();
            let lower: Option<f64> = left.parse().ok();
            let upper: Option<f64> = right[inner_pos + 2..].trim().parse().ok();
            return Some((var_name, lower, upper));
        }

        // It's "x <= 10"
        let var_name = left.to_string();
        let upper: Option<f64> = right.parse().ok();
        return Some((var_name, None, upper));
    }

    if let Some(pos) = line.find(">=") {
        let var_name = line[..pos].trim().to_string();
        let lower: Option<f64> = line[pos + 2..].trim().parse().ok();
        return Some((var_name, lower, None));
    }

    None
}

/// Build the model from parsed components.
fn build_model(
    sense: OptimizationSense,
    objective_coeffs: &[(String, f64)],
    constraints: &[(String, Vec<(String, f64)>, ConstraintSense, f64)],
    bounds: &[(String, Option<f64>, Option<f64>)],
    binaries: &[String],
) -> SolverResult<Model> {
    // Collect all variable names
    let mut var_names: Vec<String> = Vec::new();
    let mut var_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    // From objective
    for (name, _) in objective_coeffs {
        if !var_map.contains_key(name) {
            let idx = var_names.len();
            var_names.push(name.clone());
            var_map.insert(name.clone(), idx);
        }
    }

    // From constraints
    for (_, coeffs, _, _) in constraints {
        for (name, _) in coeffs {
            if !var_map.contains_key(name) {
                let idx = var_names.len();
                var_names.push(name.clone());
                var_map.insert(name.clone(), idx);
            }
        }
    }

    // Create model
    let mut model = Model::new(sense);

    // Add variables
    for name in &var_names {
        let is_binary = binaries.contains(name);
        if is_binary {
            model.add_variable(Variable::binary(name));
        } else {
            model.add_variable(Variable::continuous(name));
        }
    }

    // Set objective
    for (name, coeff) in objective_coeffs {
        if let Some(&j) = var_map.get(name) {
            model.set_objective_coeff(j, *coeff);
        }
    }

    // Add constraints
    for (con_name, coeffs, con_sense, rhs) in constraints {
        let con = match con_sense {
            ConstraintSense::LessEqual => Constraint::less_equal(con_name, *rhs),
            ConstraintSense::GreaterEqual => Constraint::greater_equal(con_name, *rhs),
            ConstraintSense::Equal => Constraint::equal(con_name, *rhs),
        };
        let idx = model.add_constraint(con);

        for (var_name, coeff) in coeffs {
            if let Some(&j) = var_map.get(var_name) {
                model.set_coefficient(idx, j, *coeff);
            }
        }
    }

    // Apply bounds
    for (var_name, lower, upper) in bounds {
        if let Some(&j) = var_map.get(var_name) {
            if let Some(lb) = lower {
                model.variables[j].lower = *lb;
            }
            if let Some(ub) = upper {
                model.variables[j].upper = *ub;
            }
        }
    }

    model.validate()?;
    Ok(model)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LpSection {
    None,
    Objective,
    Constraints,
    Bounds,
    Binaries,
    Integers,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_lp() {
        let lp = r#"minimize
  -2 x1 - 3 x2
subject to
  c1: x1 + x2 <= 4
  c2: 2 x1 + x2 <= 6
bounds
  0 <= x1 <= 10
  0 <= x2 <= 10
end
"#;
        let lines: Vec<String> = lp.lines().map(String::from).collect();
        let model = parse_lp_lines(&lines).unwrap();

        assert_eq!(model.num_vars(), 2);
        assert_eq!(model.num_constraints(), 2);
        assert!(model.objective.sense == OptimizationSense::Minimize);
        assert!((model.objective.coefficients[0] - (-2.0)).abs() < 1e-10);
        assert!((model.objective.coefficients[1] - (-3.0)).abs() < 1e-10);
    }

    #[test]
    fn test_parse_bounds() {
        let lp = r#"minimize
  x1
subject to
  c1: x1 <= 5
bounds
  0 <= x1 <= 10
end
"#;
        let lines: Vec<String> = lp.lines().map(String::from).collect();
        let model = parse_lp_lines(&lines).unwrap();

        assert!((model.variables[0].lower - 0.0).abs() < 1e-10);
        assert!((model.variables[0].upper - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_maximize() {
        let lp = r#"maximize
  3 x1 + 2 x2
subject to
  c1: x1 + x2 <= 10
end
"#;
        let lines: Vec<String> = lp.lines().map(String::from).collect();
        let model = parse_lp_lines(&lines).unwrap();

        assert!(model.objective.sense == OptimizationSense::Maximize);
    }
}
