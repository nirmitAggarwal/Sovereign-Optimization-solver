//! MPS (Mathematical Programming System) file format parser.
//!
//! Parses the fixed-format and free-format MPS standard used by MIPLIB,
//! Netlib, and virtually all commercial solvers.
//!
//! MPS sections:
//! - NAME: problem name
//! - ROWS: constraint types (N, E, L, G)
//! - COLUMNS: matrix coefficients
//! - RHS: right-hand side values
//! - RANGES: range constraints (for E rows)
//! - BOUNDS: variable bounds
//! - ENDATA: end of data

use sovereign_core::{
    Constraint, ConstraintSense, Model, OptimizationSense, SolverError, SolverResult,
    Variable, VariableKind,
};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Parse an MPS file into a Model.
pub fn parse_mps(path: impl AsRef<Path>) -> SolverResult<Model> {
    let file = fs::File::open(path.as_ref()).map_err(SolverError::Io)?;
    let reader = BufReader::new(file);
    parse_mps_reader(reader)
}

/// Parse an MPS string buffer into a Model.
pub fn parse_mps_buffer(content: &str) -> SolverResult<Model> {
    let reader = BufReader::new(std::io::Cursor::new(content.as_bytes()));
    parse_mps_reader(reader)
}

/// Parse MPS from a reader.
pub fn parse_mps_reader(reader: impl BufRead) -> SolverResult<Model> {
    let mut lines: Vec<String> = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(SolverError::Io)?;
        lines.push(line);
    }
    parse_mps_lines(&lines)
}

/// Parse MPS from pre-read lines.
fn parse_mps_lines(lines: &[String]) -> SolverResult<Model> {
    let mut section = MpsSection::None;
    let mut row_types: HashMap<String, char> = HashMap::new();
    let mut row_order: Vec<String> = Vec::new();
    let mut col_entries: Vec<(String, String, f64)> = Vec::new();
    let mut rhs_entries: Vec<(String, String, f64)> = Vec::new();
    let mut range_entries: Vec<(String, String, f64)> = Vec::new();
    let mut bound_entries: Vec<(BoundType, String, String, f64)> = Vec::new();
    let sense = OptimizationSense::Minimize;

    for (line_num, line) in lines.iter().enumerate() {
        let line = line.trim_end();
        let trimmed = line.trim();

        // Empty lines and comment lines
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }

        // Section markers
        match trimmed.to_uppercase().as_str() {
            s if s.starts_with("NAME") => {
                section = MpsSection::Name;
                continue;
            }
            "ROWS" => { section = MpsSection::Rows; continue; }
            "COLUMNS" => { section = MpsSection::Columns; continue; }
            "RHS" => { section = MpsSection::Rhs; continue; }
            "RANGES" => { section = MpsSection::Ranges; continue; }
            "BOUNDS" => { section = MpsSection::Bounds; continue; }
            "ENDATA" => break,
            _ => {}
        }

        // Parse section content
        let fields: Vec<&str> = trimmed.split_whitespace().collect();

        match section {
            MpsSection::Rows => {
                if fields.len() < 2 {
                    return Err(SolverError::ParseError {
                        line: line_num + 1,
                        message: "ROWS section: expected type and name".into(),
                    });
                }
                let row_type = fields[0].chars().next().unwrap();
                let row_name = fields[1].to_string();
                row_types.insert(row_name.clone(), row_type);
                row_order.push(row_name);
            }
            MpsSection::Columns => {
                if fields.len() < 3 {
                    return Err(SolverError::ParseError {
                        line: line_num + 1,
                        message: "COLUMNS section: expected col, row, value".into(),
                    });
                }
                let col_name = fields[0].to_string();
                let row_name = fields[1].to_string();
                let value: f64 = fields[2].parse().map_err(|_| SolverError::ParseError {
                    line: line_num + 1,
                    message: format!("cannot parse value '{}'", fields[2]),
                })?;
                col_entries.push((row_name, col_name.clone(), value));

                // Handle pairs on the same line
                if fields.len() >= 5 {
                    let row_name2 = fields[3].to_string();
                    let value2: f64 = fields[4].parse().map_err(|_| SolverError::ParseError {
                        line: line_num + 1,
                        message: format!("cannot parse value '{}'", fields[4]),
                    })?;
                    col_entries.push((row_name2, col_name, value2));
                }
            }
            MpsSection::Rhs => {
                if fields.len() >= 3 {
                    let row_name = fields[1].to_string();
                    let value: f64 = fields[2].parse().map_err(|_| SolverError::ParseError {
                        line: line_num + 1,
                        message: format!("cannot parse RHS value '{}'", fields[2]),
                    })?;
                    rhs_entries.push((fields[0].to_string(), row_name, value));

                    if fields.len() >= 5 {
                        let row_name2 = fields[3].to_string();
                        let value2: f64 = fields[4].parse().map_err(|_| SolverError::ParseError {
                            line: line_num + 1,
                            message: format!("cannot parse RHS value '{}'", fields[4]),
                        })?;
                        rhs_entries.push((fields[0].to_string(), row_name2, value2));
                    }
                }
            }
            MpsSection::Ranges => {
                if fields.len() >= 3 {
                    let row_name = fields[1].to_string();
                    let value: f64 = fields[2].parse().map_err(|_| SolverError::ParseError {
                        line: line_num + 1,
                        message: format!("cannot parse RANGES value '{}'", fields[2]),
                    })?;
                    range_entries.push((fields[0].to_string(), row_name, value));
                }
            }
            MpsSection::Bounds => {
                if fields.len() >= 3 {
                    let bound_type = match fields[0].to_uppercase().as_str() {
                        "UP" => BoundType::Upper,
                        "LO" => BoundType::Lower,
                        "FX" => BoundType::Fixed,
                        "FR" => BoundType::Free,
                        "MI" => BoundType::MinusInf,
                        "PL" => BoundType::PlusInf,
                        "BV" => BoundType::Binary,
                        "UI" => BoundType::UpperInteger,
                        "LI" => BoundType::LowerInteger,
                        _ => BoundType::Upper, // Ignore unknown bound types gracefully
                    };
                    // Format: TYPE BNDNAME COLNAME [VALUE]
                    // or:     TYPE COLNAME VALUE
                    let col_name = if fields.len() >= 4 {
                        fields[2].to_string()
                    } else if fields.len() == 3 {
                        // Could be (TYPE BNDNAME COLNAME) or (TYPE COLNAME VALUE)
                        // If third field is not a number, it's a column name
                        if fields[2].parse::<f64>().is_err() {
                            fields[2].to_string()
                        } else {
                            fields[1].to_string()
                        }
                    } else {
                        fields[1].to_string()
                    };
                    let value: f64 = if fields.len() >= 4 && !fields[3].is_empty() {
                        fields[3].parse().unwrap_or(0.0)
                    } else if fields.len() == 3 && !fields[2].is_empty() {
                        fields[2].parse().unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    bound_entries.push((bound_type, col_name, fields[0].to_string(), value));
                }
            }
            _ => {}
        }
    }

    // --- Build the model ---

    // Collect column names in order of appearance
    let mut col_names_ordered: Vec<String> = Vec::new();
    let mut col_name_set: HashMap<String, usize> = HashMap::new();
    for (_, col_name, _) in &col_entries {
        if !col_name_set.contains_key(col_name) {
            let idx = col_names_ordered.len();
            col_names_ordered.push(col_name.clone());
            col_name_set.insert(col_name.clone(), idx);
        }
    }

    let num_vars = col_names_ordered.len();

    // Separate objective row (N) from constraint rows
    let mut model = Model::new(sense);

    // Create variables with default bounds [0, +inf)
    for name in &col_names_ordered {
        model.add_variable(Variable::continuous(name));
    }

    // Identify objective row
    let mut objective_row: Option<String> = None;
    let mut constraint_rows: Vec<String> = Vec::new();

    for row_name in &row_order {
        match row_types.get(row_name) {
            Some(&'N') | Some(&'n') => {
                objective_row = Some(row_name.clone());
            }
            _ => {
                constraint_rows.push(row_name.clone());
            }
        }
    }

    // Add constraints
    let mut row_index_map: HashMap<String, usize> = HashMap::new();
    for row_name in &constraint_rows {
        let sense = match row_types.get(row_name) {
            Some(&'L') | Some(&'l') => ConstraintSense::LessEqual,
            Some(&'G') | Some(&'g') => ConstraintSense::GreaterEqual,
            Some(&'E') | Some(&'e') => ConstraintSense::Equal,
            _ => ConstraintSense::LessEqual,
        };
        let idx = model.add_constraint(Constraint::less_equal(row_name, 0.0));
        model.constraints[idx].sense = sense;
        row_index_map.insert(row_name.clone(), idx);
    }

    // Add coefficients
    for (row_name, col_name, value) in &col_entries {
        if objective_row.as_ref() == Some(row_name) {
            if let Some(&cj) = col_name_set.get(col_name) {
                model.set_objective_coeff(cj, *value);
            }
            continue;
        }
        if let Some(&ri) = row_index_map.get(row_name) {
            if let Some(&cj) = col_name_set.get(col_name) {
                model.set_coefficient(ri, cj, *value);
            }
        }
    }

    // Set RHS
    for (_rhs_name, row_name, value) in &rhs_entries {
        if let Some(&ri) = row_index_map.get(row_name) {
            model.constraints[ri].rhs = *value;
        }
    }

    // Apply bounds
    let mut lower_bounds = vec![0.0f64; num_vars];
    let mut upper_bounds = vec![f64::INFINITY; num_vars];
    let mut var_kinds = vec![VariableKind::Continuous; num_vars];

    for (bt, col_name, _bt_str, value) in &bound_entries {
        if let Some(&cj) = col_name_set.get(col_name) {
            match bt {
                BoundType::Upper => upper_bounds[cj] = *value,
                BoundType::Lower => lower_bounds[cj] = *value,
                BoundType::Fixed => {
                    lower_bounds[cj] = *value;
                    upper_bounds[cj] = *value;
                }
                BoundType::Free => {
                    lower_bounds[cj] = f64::NEG_INFINITY;
                    upper_bounds[cj] = f64::INFINITY;
                }
                BoundType::MinusInf => lower_bounds[cj] = f64::NEG_INFINITY,
                BoundType::PlusInf => upper_bounds[cj] = f64::INFINITY,
                BoundType::Binary => {
                    lower_bounds[cj] = 0.0;
                    upper_bounds[cj] = 1.0;
                    var_kinds[cj] = VariableKind::Binary;
                }
                BoundType::UpperInteger => {
                    upper_bounds[cj] = *value;
                    var_kinds[cj] = VariableKind::Integer;
                }
                BoundType::LowerInteger => {
                    lower_bounds[cj] = *value;
                    var_kinds[cj] = VariableKind::Integer;
                }
            }
        }
    }

    // Apply bounds to model variables
    for j in 0..num_vars {
        model.variables[j].lower = lower_bounds[j];
        model.variables[j].upper = upper_bounds[j];
        model.variables[j].kind = var_kinds[j];
    }

    model.validate()?;
    Ok(model)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MpsSection {
    None,
    Name,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundType {
    Upper,
    Lower,
    UpperInteger,
    LowerInteger,
    Fixed,
    Free,
    MinusInf,
    PlusInf,
    Binary,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_mps() {
        let mps = r#"NAME          SIMPLE
ROWS
 N  OBJ
 L  C1
 COLUMNS
    X1        OBJ             -1
    X1        C1               1
    X2        OBJ             -2
    X2        C1               1
RHS
    RHS       C1               4
BOUNDS
 UP BND       X1               3
ENDATA
"#;
        let lines: Vec<String> = mps.lines().map(String::from).collect();
        let model = parse_mps_lines(&lines).unwrap();

        assert_eq!(model.num_vars(), 2);
        assert_eq!(model.num_constraints(), 1);
        assert!((model.objective.coefficients[0] - (-1.0)).abs() < 1e-10);
        assert!((model.objective.coefficients[1] - (-2.0)).abs() < 1e-10);
        assert!((model.constraints[0].rhs - 4.0).abs() < 1e-10);
        assert!((model.variables[0].upper - 3.0).abs() < 1e-10);
    }
}
