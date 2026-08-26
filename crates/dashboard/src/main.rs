//! # Sovereign Dashboard
//!
//! Production-grade web dashboard for the sovereign optimization solver.
//! Provides a comprehensive visual interface for solving LP, MILP, QP problems,
//! managing problem libraries, comparing solutions, and tracking usage history.

use actix_cors::Cors;
use actix_web::{web, App, HttpResponse, HttpServer, middleware};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use sovereign_core::{
    compute_sensitivity, Constraint, ConstraintSense, Model, OptimizationSense, Variable,
    VariableKind,
};
use sovereign_ipm::{IpmConfig, IpmSolver};
use sovereign_milp::{MilpConfig, MilpSolver};
use sovereign_simplex::SimplexSolver;

const INDEX_HTML: &str = include_str!("../static/index.html");

// ============================================================================
// Data Types
// ============================================================================

struct AppState {
    stats: Mutex<SolverStats>,
    history: Mutex<Vec<SolveHistoryEntry>>,
    library: Mutex<Vec<LibraryProblem>>,
    data_dir: PathBuf,
}

// ============================================================================
// Persistence
// ============================================================================

#[derive(Serialize, Deserialize, Default)]
struct PersistedData {
    stats: SolverStats,
    history: Vec<SolveHistoryEntry>,
    library: Vec<LibraryProblem>,
}

fn load_persisted_data(data_dir: &PathBuf) -> PersistedData {
    let path = data_dir.join("dashboard.json");
    match fs::read_to_string(&path) {
        Ok(contents) => serde_json::from_str(&contents).unwrap_or_default(),
        Err(_) => PersistedData::default(),
    }
}

fn save_persisted_data(data_dir: &PathBuf, data: &PersistedData) {
    let path = data_dir.join("dashboard.json");
    let tmp = data_dir.join("dashboard.json.tmp");
    match serde_json::to_string_pretty(data) {
        Ok(json) => {
            let mut file = match fs::File::create(&tmp) {
                Ok(f) => f,
                Err(e) => { log::error!("Failed to create tmp file: {}", e); return; }
            };
            if file.write_all(json.as_bytes()).is_err() { return; }
            if file.flush().is_err() { return; }
            if fs::rename(&tmp, &path).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
        Err(e) => log::error!("Failed to serialize data: {}", e),
    }
}

fn persist_stats(data_dir: &PathBuf, stats: &SolverStats, history: &[SolveHistoryEntry], library: &[LibraryProblem]) {
    save_persisted_data(data_dir, &PersistedData {
        stats: stats.clone(),
        history: history.to_vec(),
        library: library.to_vec(),
    });
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SolverStats {
    total_solves: usize,
    total_solved: usize,
    total_failed: usize,
    avg_solve_time_ms: f64,
    last_solve_time_ms: f64,
    last_status: String,
    last_objective: f64,
}

impl Default for SolverStats {
    fn default() -> Self {
        Self {
            total_solves: 0,
            total_solved: 0,
            total_failed: 0,
            avg_solve_time_ms: 0.0,
            last_solve_time_ms: 0.0,
            last_status: "None".into(),
            last_objective: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SolveHistoryEntry {
    id: usize,
    timestamp: String,
    problem_name: String,
    method: String,
    status: String,
    objective: f64,
    variables: usize,
    constraints: usize,
    iterations: usize,
    solve_time_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LibraryProblem {
    id: usize,
    name: String,
    description: String,
    kind: String, // LP, MILP, QP
    problem: ProblemData,
    created_at: String,
}

#[derive(Debug, Deserialize)]
struct SolveRequest {
    problem: ProblemData,
    method: String,
    problem_name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct ProblemData {
    sense: String,
    variables: Vec<VariableData>,
    objective: Vec<f64>,
    constraints: Vec<ConstraintData>,
    quadratic: Option<Vec<(usize, usize, f64)>>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct VariableData {
    name: String,
    lower: f64,
    upper: f64,
    kind: String,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct ConstraintData {
    name: String,
    sense: String,
    rhs: f64,
    coefficients: Vec<(usize, f64)>,
}

#[derive(Debug, Serialize)]
struct SolveResponse {
    success: bool,
    status: String,
    objective_value: f64,
    variable_values: Vec<f64>,
    variable_names: Vec<String>,
    constraint_names: Vec<String>,
    iterations: usize,
    solve_time_ms: f64,
    dual_values: Option<Vec<f64>>,
    sensitivity: Option<SensitivityReportData>,
    history_id: usize,
}

#[derive(Debug, Serialize)]
struct SensitivityReportData {
    shadow_prices: Vec<ShadowPriceData>,
}

#[derive(Debug, Serialize)]
struct ShadowPriceData {
    constraint_name: String,
    value: f64,
    is_active: bool,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: String,
    version: String,
    gpu_available: bool,
}

#[derive(Debug, Serialize)]
struct ModelStatsResponse {
    num_vars: usize,
    num_constraints: usize,
    num_nonzeros: usize,
    num_integer_vars: usize,
    num_binary_vars: usize,
    density: f64,
    sense: String,
    var_types: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct SaveProblemRequest {
    name: String,
    description: String,
    problem: ProblemData,
}

#[derive(Debug, Deserialize)]
struct CompareRequest {
    problems: Vec<CompareProblem>,
    method: String,
}

#[derive(Debug, Deserialize)]
struct CompareProblem {
    name: String,
    problem: ProblemData,
}

#[derive(Debug, Serialize)]
struct CompareResult {
    results: Vec<CompareEntry>,
}

#[derive(Debug, Serialize)]
struct CompareEntry {
    name: String,
    status: String,
    objective: f64,
    iterations: usize,
    solve_time_ms: f64,
    variables: Vec<f64>,
}

#[derive(Debug, Serialize)]
struct HistoryResponse {
    entries: Vec<SolveHistoryEntry>,
    total: usize,
}

#[derive(Debug, Serialize)]
struct LibraryResponse {
    problems: Vec<LibraryProblem>,
    total: usize,
}

#[derive(Debug, Deserialize)]
struct UploadRequest {
    content: String,
    format: String, // "mps" or "lp"
}

// ============================================================================
// API Handlers
// ============================================================================

async fn serve_index() -> HttpResponse {
    HttpResponse::Ok()
        .content_type("text/html; charset=utf-8")
        .body(INDEX_HTML)
}

async fn health_check() -> HttpResponse {
    HttpResponse::Ok().json(HealthResponse {
        status: "ok".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        gpu_available: sovereign_gpu::gpu_available(),
    })
}

async fn get_stats(data: web::Data<AppState>) -> HttpResponse {
    let stats = data.stats.lock().unwrap().clone();
    HttpResponse::Ok().json(stats)
}

async fn solve_problem(
    data: web::Data<AppState>,
    req: web::Json<SolveRequest>,
) -> HttpResponse {
    let start = Instant::now();
    let problem_name = req.problem_name.clone().unwrap_or_else(|| "Custom Problem".into());

    let model = match build_model(&req.problem) {
        Ok(m) => m,
        Err(e) => {
            return HttpResponse::BadRequest().json(serde_json::json!({
                "success": false,
                "status": format!("Model error: {}", e),
            }));
        }
    };

    let result = match req.method.as_str() {
        "simplex" => solve_simplex(&model),
        "ipm" => solve_ipm(&model),
        "milp" => solve_milp(&model),
        _ => solve_auto(&model),
    };

    let elapsed = start.elapsed().as_secs_f64() * 1000.0;

    // Update stats
    let history_id;
    {
        let mut stats = data.stats.lock().unwrap();
        stats.total_solves += 1;
        stats.last_solve_time_ms = elapsed;
        if stats.total_solves > 1 {
            stats.avg_solve_time_ms =
                (stats.avg_solve_time_ms * (stats.total_solves - 1) as f64 + elapsed)
                    / stats.total_solves as f64;
        } else {
            stats.avg_solve_time_ms = elapsed;
        }

        match &result {
            Ok(sol) => {
                stats.total_solved += 1;
                stats.last_status = sol.status.to_string();
                stats.last_objective = sol.objective_value;
            }
            Err(_) => {
                stats.total_failed += 1;
                stats.last_status = "Error".into();
            }
        }
    }

    // Record in history and persist
    {
        let mut history = data.history.lock().unwrap();
        let id = history.len() + 1;
        history_id = id;
        let entry = SolveHistoryEntry {
            id,
            timestamp: chrono_now(),
            problem_name,
            method: req.method.clone(),
            status: match &result {
                Ok(sol) => sol.status.to_string(),
                Err(_) => "Error".into(),
            },
            objective: match &result {
                Ok(sol) => sol.objective_value,
                Err(_) => 0.0,
            },
            variables: model.num_vars(),
            constraints: model.num_constraints(),
            iterations: match &result {
                Ok(sol) => sol.stats.simplex_iterations + sol.stats.ipm_iterations,
                Err(_) => 0,
            },
            solve_time_ms: elapsed,
        };
        history.push(entry);
        // Keep last 500 entries
        if history.len() > 500 {
            let drain_count = history.len() - 500;
            history.drain(..drain_count);
        }
        // Persist to disk
        let stats = data.stats.lock().unwrap().clone();
        let library = data.library.lock().unwrap().clone();
        persist_stats(&data.data_dir, &stats, &history, &library);
    }

    match result {
        Ok(sol) => {
            let sensitivity = compute_sensitivity(&model, &sol);
            let var_names: Vec<String> = req.problem.variables.iter().map(|v| v.name.clone()).collect();
            let con_names: Vec<String> = req.problem.constraints.iter().map(|c| c.name.clone()).collect();

            HttpResponse::Ok().json(SolveResponse {
                success: true,
                status: sol.status.to_string(),
                objective_value: sol.objective_value,
                variable_values: sol.variable_values.clone(),
                variable_names: var_names,
                constraint_names: con_names,
                iterations: sol.stats.simplex_iterations + sol.stats.ipm_iterations,
                solve_time_ms: elapsed,
                dual_values: sol.dual_values,
                sensitivity: Some(SensitivityReportData {
                    shadow_prices: sensitivity
                        .shadow_prices
                        .iter()
                        .map(|sp| ShadowPriceData {
                            constraint_name: sp.constraint_name.clone(),
                            value: sp.value,
                            is_active: sp.is_active,
                        })
                        .collect(),
                }),
                history_id,
            })
        }
        Err(e) => HttpResponse::Ok().json(SolveResponse {
            success: false,
            status: format!("Error: {}", e),
            objective_value: 0.0,
            variable_values: vec![],
            variable_names: vec![],
            constraint_names: vec![],
            iterations: 0,
            solve_time_ms: elapsed,
            dual_values: None,
            sensitivity: None,
            history_id,
        }),
    }
}

async fn get_history(data: web::Data<AppState>) -> HttpResponse {
    let history = data.history.lock().unwrap().clone();
    let total = history.len();
    HttpResponse::Ok().json(HistoryResponse { entries: history, total })
}

async fn clear_history(data: web::Data<AppState>) -> HttpResponse {
    let mut history = data.history.lock().unwrap();
    history.clear();
    let stats = data.stats.lock().unwrap().clone();
    let library = data.library.lock().unwrap().clone();
    persist_stats(&data.data_dir, &stats, &history, &library);
    HttpResponse::Ok().json(serde_json::json!({"ok": true}))
}

async fn save_problem(
    data: web::Data<AppState>,
    req: web::Json<SaveProblemRequest>,
) -> HttpResponse {
    let id;
    {
        let mut library = data.library.lock().unwrap();
        id = library.len() + 1;
        let is_mip = req.problem.variables.iter().any(|v| v.kind == "integer" || v.kind == "binary");
        let is_qp = req.problem.quadratic.is_some();

        let kind = if is_mip {
            "MILP"
        } else if is_qp {
            "QP"
        } else {
            "LP"
        }
        .to_string();

        let entry = LibraryProblem {
            id,
            name: req.name.clone(),
            description: req.description.clone(),
            kind,
            problem: req.problem.clone(),
            created_at: chrono_now(),
        };
        library.push(entry);
    }
    let stats = data.stats.lock().unwrap().clone();
    let history = data.history.lock().unwrap().clone();
    let library = data.library.lock().unwrap().clone();
    persist_stats(&data.data_dir, &stats, &history, &library);
    HttpResponse::Ok().json(serde_json::json!({"ok": true, "id": id}))
}

async fn get_library(data: web::Data<AppState>) -> HttpResponse {
    let library = data.library.lock().unwrap().clone();
    let total = library.len();
    HttpResponse::Ok().json(LibraryResponse { problems: library, total })
}

async fn load_from_library(
    data: web::Data<AppState>,
    path: web::Path<usize>,
) -> HttpResponse {
    let id = path.into_inner();
    let library = data.library.lock().unwrap();
    match library.iter().find(|p| p.id == id) {
        Some(problem) => HttpResponse::Ok().json(serde_json::json!({
            "problem": problem.problem,
            "name": problem.name,
            "description": problem.description,
        })),
        None => HttpResponse::NotFound().json(serde_json::json!({"error": "Problem not found"})),
    }
}

async fn delete_from_library(
    data: web::Data<AppState>,
    path: web::Path<usize>,
) -> HttpResponse {
    let id = path.into_inner();
    let removed;
    {
        let mut library = data.library.lock().unwrap();
        let before = library.len();
        library.retain(|p| p.id != id);
        removed = before != library.len();
    }
    let stats = data.stats.lock().unwrap().clone();
    let history = data.history.lock().unwrap().clone();
    let library = data.library.lock().unwrap().clone();
    persist_stats(&data.data_dir, &stats, &history, &library);
    HttpResponse::Ok().json(serde_json::json!({"ok": removed}))
}

async fn compute_model_stats(
    req: web::Json<ProblemData>,
) -> HttpResponse {
    match build_model(&req) {
        Ok(model) => {
            let density = if model.num_vars() > 0 && model.num_constraints() > 0 {
                model.num_nonzeros() as f64 / (model.num_vars() as f64 * model.num_constraints() as f64) * 100.0
            } else {
                0.0
            };

            let var_types: Vec<String> = model.variables.iter().map(|v| {
                if v.is_binary() { "binary".into() }
                else if v.is_integer() { "integer".into() }
                else { "continuous".into() }
            }).collect();

            HttpResponse::Ok().json(ModelStatsResponse {
                num_vars: model.num_vars(),
                num_constraints: model.num_constraints(),
                num_nonzeros: model.num_nonzeros(),
                num_integer_vars: model.num_integer_vars(),
                num_binary_vars: model.num_binary_vars(),
                density,
                sense: format!("{:?}", model.objective.sense),
                var_types,
            })
        }
        Err(e) => HttpResponse::BadRequest().json(serde_json::json!({"error": e.to_string()})),
    }
}

async fn compare_solvers(
    _data: web::Data<AppState>,
    req: web::Json<CompareRequest>,
) -> HttpResponse {
    let mut results = Vec::new();

    for p in &req.problems {
        if let Ok(model) = build_model(&p.problem) {
            let methods = if req.method == "all" {
                vec!["simplex", "ipm"]
            } else {
                vec![req.method.as_str()]
            };

            for &method in &methods {
                let start = Instant::now();
                let result = match method {
                    "simplex" => solve_simplex(&model),
                    "ipm" => solve_ipm(&model),
                    "milp" => solve_milp(&model),
                    _ => solve_auto(&model),
                };
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;

                match result {
                    Ok(sol) => {
                        results.push(CompareEntry {
                            name: format!("{} ({})", p.name, method),
                            status: sol.status.to_string(),
                            objective: sol.objective_value,
                            iterations: sol.stats.simplex_iterations + sol.stats.ipm_iterations,
                            solve_time_ms: elapsed,
                            variables: sol.variable_values,
                        });
                    }
                    Err(e) => {
                        results.push(CompareEntry {
                            name: format!("{} ({})", p.name, method),
                            status: format!("Error: {}", e),
                            objective: 0.0,
                            iterations: 0,
                            solve_time_ms: elapsed,
                            variables: vec![],
                        });
                    }
                }
            }
        }
    }

    HttpResponse::Ok().json(CompareResult { results })
}

async fn upload_problem(
    data: web::Data<AppState>,
    req: web::Json<UploadRequest>,
) -> HttpResponse {
    use std::io::BufReader;

    let cursor = std::io::Cursor::new(req.content.as_bytes());
    let reader = BufReader::new(cursor);

    let model_result = match req.format.as_str() {
        "lp" => sovereign_io::parse_lp_reader(reader),
        _ => sovereign_io::parse_mps_buffer(&req.content),
    };

    match model_result {
        Ok(model) => {
            let problem_data = model_to_problem_data(&model);
            // Auto-save to library
            let lib_id;
            {
                let mut library = data.library.lock().unwrap();
                lib_id = library.len() + 1;
                let is_mip = model.is_mip();
                library.push(LibraryProblem {
                    id: lib_id,
                    name: format!("Uploaded #{}", lib_id),
                    description: format!("Uploaded {} problem ({} vars, {} cons)", if is_mip { "MILP" } else { "LP" }, model.num_vars(), model.num_constraints()),
                    kind: if is_mip { "MILP".into() } else { "LP".into() },
                    problem: problem_data.clone(),
                    created_at: chrono_now(),
                });
            }
            let stats = data.stats.lock().unwrap().clone();
            let history = data.history.lock().unwrap().clone();
            let library = data.library.lock().unwrap().clone();
            persist_stats(&data.data_dir, &stats, &history, &library);

            HttpResponse::Ok().json(serde_json::json!({
                "ok": true,
                "problem": problem_data,
                "stats": {
                    "variables": model.num_vars(),
                    "constraints": model.num_constraints(),
                    "nonzeros": model.num_nonzeros(),
                },
                "library_id": lib_id,
            }))
        }
        Err(e) => HttpResponse::BadRequest().json(serde_json::json!({
            "error": format!("Parse error: {}", e),
        })),
    }
}

async fn get_demo(path: web::Path<String>) -> HttpResponse {
    let demo_name = path.into_inner();
    let problem = match demo_name.as_str() {
        "knapsack" => demo_knapsack(),
        "production" => demo_production(),
        "portfolio" => demo_portfolio(),
        "transport" => demo_transport(),
        _ => demo_simple(),
    };
    HttpResponse::Ok().json(problem)
}

async fn list_demos() -> HttpResponse {
    #[derive(Serialize)]
    struct DemoInfo { name: String, description: String, kind: String }
    HttpResponse::Ok().json(vec![
        DemoInfo { name: "simple".into(), description: "Simple 2-variable LP".into(), kind: "LP".into() },
        DemoInfo { name: "production".into(), description: "Production planning MILP".into(), kind: "MILP".into() },
        DemoInfo { name: "knapsack".into(), description: "Binary knapsack problem".into(), kind: "MILP".into() },
        DemoInfo { name: "portfolio".into(), description: "Portfolio optimization QP".into(), kind: "QP".into() },
        DemoInfo { name: "transport".into(), description: "Transportation problem LP".into(), kind: "LP".into() },
    ])
}

// ============================================================================
// Solver Functions
// ============================================================================

fn solve_simplex(model: &Model) -> Result<sovereign_core::SolverSolution, String> {
    SimplexSolver::solve(model).map_err(|e| e.to_string())
}

fn solve_ipm(model: &Model) -> Result<sovereign_core::SolverSolution, String> {
    IpmSolver::new(model.clone(), IpmConfig::default())
        .solve()
        .map_err(|e| e.to_string())
}

fn solve_milp(model: &Model) -> Result<sovereign_core::SolverSolution, String> {
    MilpSolver::new(model.clone(), MilpConfig::default())
        .solve()
        .map_err(|e| e.to_string())
}

fn solve_auto(model: &Model) -> Result<sovereign_core::SolverSolution, String> {
    if model.is_mip() {
        solve_milp(model)
    } else {
        solve_simplex(model).or_else(|_| solve_ipm(model))
    }
}

fn build_model(data: &ProblemData) -> Result<Model, String> {
    let sense = match data.sense.as_str() {
        "minimize" | "min" => OptimizationSense::Minimize,
        "maximize" | "max" => OptimizationSense::Maximize,
        _ => return Err(format!("Unknown sense: {}", data.sense)),
    };

    let mut model = Model::new(sense);

    for var_data in &data.variables {
        let kind = match var_data.kind.as_str() {
            "integer" => VariableKind::Integer,
            "binary" => VariableKind::Binary,
            _ => VariableKind::Continuous,
        };
        let mut var = match kind {
            VariableKind::Binary => Variable::binary(&var_data.name),
            VariableKind::Integer => Variable::integer(&var_data.name),
            VariableKind::Continuous => Variable::continuous(&var_data.name),
        };
        var.lower = var_data.lower;
        var.upper = var_data.upper;
        model.add_variable(var);
    }

    for (j, &coeff) in data.objective.iter().enumerate() {
        model.set_objective_coeff(j, coeff);
    }

    for con_data in &data.constraints {
        let sense = match con_data.sense.as_str() {
            "<=" | "le" => ConstraintSense::LessEqual,
            ">=" | "ge" => ConstraintSense::GreaterEqual,
            "=" | "eq" => ConstraintSense::Equal,
            _ => return Err(format!("Unknown sense: {}", con_data.sense)),
        };
        let con = match sense {
            ConstraintSense::LessEqual => Constraint::less_equal(&con_data.name, con_data.rhs),
            ConstraintSense::GreaterEqual => Constraint::greater_equal(&con_data.name, con_data.rhs),
            ConstraintSense::Equal => Constraint::equal(&con_data.name, con_data.rhs),
        };
        let idx = model.add_constraint(con);
        for &(col, coeff) in &con_data.coefficients {
            model.set_coefficient(idx, col, coeff);
        }
    }

    if let Some(ref quad) = data.quadratic {
        for &(row, col, val) in quad {
            model.set_quadratic_coeff(row, col, val);
        }
    }

    model.validate().map_err(|e| e.to_string())?;
    Ok(model)
}

fn model_to_problem_data(model: &Model) -> ProblemData {
    let variables: Vec<VariableData> = model.variables.iter().map(|v| {
        VariableData {
            name: v.name.clone(),
            lower: v.lower,
            upper: v.upper,
            kind: if v.is_binary() { "binary".into() } else if v.is_integer() { "integer".into() } else { "continuous".into() },
        }
    }).collect();

    let objective = model.objective.coefficients.clone();

    let constraints: Vec<ConstraintData> = model.constraints.iter().enumerate().map(|(i, c)| {
        let coeffs: Vec<(usize, f64)> = model.triplets.iter()
            .filter(|&&(r, _, _)| r == i)
            .map(|&(_, col, val)| (col, val))
            .collect();
        ConstraintData {
            name: c.name.clone(),
            sense: match c.sense {
                ConstraintSense::LessEqual => "<=".into(),
                ConstraintSense::GreaterEqual => ">=".into(),
                ConstraintSense::Equal => "=".into(),
            },
            rhs: c.rhs,
            coefficients: coeffs,
        }
    }).collect();

    let quadratic = if model.quadratic_triplets.is_empty() {
        None
    } else {
        Some(model.quadratic_triplets.iter().map(|&(r, c, v)| (r, c, v)).collect())
    };

    ProblemData { sense: format!("{:?}", model.objective.sense).to_lowercase(), variables, objective, constraints, quadratic }
}

fn chrono_now() -> String {
    let duration = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = duration.as_secs();
    // Simple date formatting without external deps
    let days = secs / 86400;
    let time_of_day = secs % 86400;
    let hours = time_of_day / 3600;
    let minutes = (time_of_day % 3600) / 60;
    let seconds = time_of_day % 60;
    // Days since epoch to Y-M-D (simplified)
    let y = 1970 + days / 365;
    let m = ((days % 365) / 30 + 1).min(12);
    let d = (days % 30) + 1;
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", y, m, d, hours, minutes, seconds)
}

// ============================================================================
// Demo Problems
// ============================================================================

fn demo_simple() -> ProblemData {
    ProblemData {
        sense: "minimize".into(),
        variables: vec![
            VariableData { name: "x1".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x2".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
        ],
        objective: vec![-1.0, -2.0],
        constraints: vec![
            ConstraintData { name: "c1".into(), sense: "<=".into(), rhs: 4.0, coefficients: vec![(0, 1.0), (1, 1.0)] },
            ConstraintData { name: "c2".into(), sense: "<=".into(), rhs: 6.0, coefficients: vec![(0, 2.0), (1, 1.0)] },
        ],
        quadratic: None,
    }
}

fn demo_knapsack() -> ProblemData {
    ProblemData {
        sense: "maximize".into(),
        variables: vec![
            VariableData { name: "y1".into(), lower: 0.0, upper: 1.0, kind: "binary".into() },
            VariableData { name: "y2".into(), lower: 0.0, upper: 1.0, kind: "binary".into() },
            VariableData { name: "y3".into(), lower: 0.0, upper: 1.0, kind: "binary".into() },
            VariableData { name: "y4".into(), lower: 0.0, upper: 1.0, kind: "binary".into() },
            VariableData { name: "y5".into(), lower: 0.0, upper: 1.0, kind: "binary".into() },
        ],
        objective: vec![10.0, 20.0, 15.0, 25.0, 30.0],
        constraints: vec![
            ConstraintData { name: "weight".into(), sense: "<=".into(), rhs: 50.0, coefficients: vec![(0, 5.0), (1, 10.0), (2, 8.0), (3, 15.0), (4, 20.0)] },
        ],
        quadratic: None,
    }
}

fn demo_production() -> ProblemData {
    ProblemData {
        sense: "maximize".into(),
        variables: vec![
            VariableData { name: "A".into(), lower: 0.0, upper: 1e20, kind: "integer".into() },
            VariableData { name: "B".into(), lower: 0.0, upper: 1e20, kind: "integer".into() },
        ],
        objective: vec![40.0, 30.0],
        constraints: vec![
            ConstraintData { name: "labor".into(), sense: "<=".into(), rhs: 120.0, coefficients: vec![(0, 3.0), (1, 2.0)] },
            ConstraintData { name: "material".into(), sense: "<=".into(), rhs: 100.0, coefficients: vec![(0, 2.0), (1, 4.0)] },
        ],
        quadratic: None,
    }
}

fn demo_portfolio() -> ProblemData {
    ProblemData {
        sense: "minimize".into(),
        variables: vec![
            VariableData { name: "w1".into(), lower: 0.0, upper: 1.0, kind: "continuous".into() },
            VariableData { name: "w2".into(), lower: 0.0, upper: 1.0, kind: "continuous".into() },
            VariableData { name: "w3".into(), lower: 0.0, upper: 1.0, kind: "continuous".into() },
        ],
        objective: vec![0.0, 0.0, 0.0],
        constraints: vec![
            ConstraintData { name: "budget".into(), sense: "=".into(), rhs: 1.0, coefficients: vec![(0, 1.0), (1, 1.0), (2, 1.0)] },
        ],
        quadratic: Some(vec![
            (0, 0, 0.04), (0, 1, 0.01), (0, 2, 0.02),
            (1, 0, 0.01), (1, 1, 0.09), (1, 2, 0.03),
            (2, 0, 0.02), (2, 1, 0.03), (2, 2, 0.16),
        ]),
    }
}

fn demo_transport() -> ProblemData {
    ProblemData {
        sense: "minimize".into(),
        variables: vec![
            VariableData { name: "x11".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x12".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x13".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x14".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x21".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x22".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x23".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x24".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x31".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x32".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x33".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
            VariableData { name: "x34".into(), lower: 0.0, upper: 1e20, kind: "continuous".into() },
        ],
        objective: vec![2.0, 3.0, 1.0, 4.0, 5.0, 2.0, 3.0, 1.0, 4.0, 1.0, 2.0, 3.0],
        constraints: vec![
            ConstraintData { name: "supply1".into(), sense: "<=".into(), rhs: 30.0, coefficients: vec![(0,1.0),(1,1.0),(2,1.0),(3,1.0)] },
            ConstraintData { name: "supply2".into(), sense: "<=".into(), rhs: 50.0, coefficients: vec![(4,1.0),(5,1.0),(6,1.0),(7,1.0)] },
            ConstraintData { name: "supply3".into(), sense: "<=".into(), rhs: 40.0, coefficients: vec![(8,1.0),(9,1.0),(10,1.0),(11,1.0)] },
            ConstraintData { name: "demand1".into(), sense: ">=".into(), rhs: 20.0, coefficients: vec![(0,1.0),(4,1.0),(8,1.0)] },
            ConstraintData { name: "demand2".into(), sense: ">=".into(), rhs: 25.0, coefficients: vec![(1,1.0),(5,1.0),(9,1.0)] },
            ConstraintData { name: "demand3".into(), sense: ">=".into(), rhs: 35.0, coefficients: vec![(2,1.0),(6,1.0),(10,1.0)] },
            ConstraintData { name: "demand4".into(), sense: ">=".into(), rhs: 20.0, coefficients: vec![(3,1.0),(7,1.0),(11,1.0)] },
        ],
        quadratic: None,
    }
}

// ============================================================================
// Main
// ============================================================================

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    env_logger::init_from_env(env_logger::Env::default().default_filter_or("info"));

    let port: u16 = std::env::var("PORT")
        .unwrap_or_else(|_| "8080".into())
        .parse()
        .unwrap_or(8080);

    let data_dir = std::env::var("DATA_DIR")
        .unwrap_or_else(|_| "./dashboard_data".into());
    let _ = fs::create_dir_all(&data_dir); // ensure data directory exists

    let data_dir_path = PathBuf::from(&data_dir);
    let persisted = load_persisted_data(&data_dir_path);
    let loaded_history = persisted.history.len();
    let loaded_library = persisted.library.len();
    let loaded_solves = persisted.stats.total_solves;

    let state = web::Data::new(AppState {
        stats: Mutex::new(persisted.stats),
        history: Mutex::new(persisted.history),
        library: Mutex::new(persisted.library),
        data_dir: data_dir_path,
    });

    if loaded_solves > 0 || loaded_history > 0 || loaded_library > 0 {
        log::info!("Loaded persisted data: {} solves, {} history entries, {} library problems", loaded_solves, loaded_history, loaded_library);
    }

    log::info!("Starting Sovereign Dashboard at http://localhost:{}", port);

    HttpServer::new(move || {
        let cors = Cors::permissive();

        App::new()
            .wrap(cors)
            .wrap(middleware::Logger::default())
            .app_data(state.clone())
            // Core
            .route("/api/health", web::get().to(health_check))
            .route("/api/stats", web::get().to(get_stats))
            // Solver
            .route("/api/solve", web::post().to(solve_problem))
            .route("/api/compare", web::post().to(compare_solvers))
            // Model
            .route("/api/model/stats", web::post().to(compute_model_stats))
            .route("/api/upload", web::post().to(upload_problem))
            // Demos
            .route("/api/demos", web::get().to(list_demos))
            .route("/api/demo/{name}", web::get().to(get_demo))
            // History
            .route("/api/history", web::get().to(get_history))
            .route("/api/history", web::delete().to(clear_history))
            // Library
            .route("/api/library", web::get().to(get_library))
            .route("/api/library", web::post().to(save_problem))
            .route("/api/library/{id}", web::get().to(load_from_library))
            .route("/api/library/{id}", web::delete().to(delete_from_library))
            // Serve embedded SPA — default_service catches all non-API routes
            .default_service(web::route().to(serve_index))
    })
    .bind(format!("0.0.0.0:{}", port))?
    .run()
    .await
}
