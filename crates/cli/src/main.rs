//! # Sovereign CLI
//!
//! Command-line interface for the sovereign optimization solver.
//!
//! Usage:
//!   sovereign solve <problem.mps> [--method simplex|ipm|auto] [--time-limit 3600]
//!   sovereign validate <problem.mps>
//!   sovereign benchmark [--size small|medium|large]
//!   sovereign dashboard [--port 8080]

mod benchmark;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

use sovereign_io::parse_mps;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "sovereign",
    about = "Sovereign Mathematical Optimization Solver",
    version = env!("CARGO_PKG_VERSION"),
    long_about = "A sovereign LP/MILP/QP solver built from mathematical first principles in Rust."
)]
struct Cli {
    /// Enable verbose logging.
    #[arg(short, long, global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Solve an optimization problem from a file.
    Solve {
        /// Path to the problem file (MPS format).
        #[arg(value_name = "FILE")]
        file: PathBuf,

        /// Solver method to use.
        #[arg(short, long, value_enum, default_value_t = Method::Auto)]
        method: Method,

        /// Time limit in seconds.
        #[arg(short = 'T', long, default_value_t = 3600)]
        time_limit: u64,

        /// Print the solution values.
        #[arg(short, long)]
        print_solution: bool,

        /// Write solution to a file.
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Validate a problem file (check format without solving).
    Validate {
        /// Path to the problem file.
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },

    /// Display problem statistics.
    Stats {
        /// Path to the problem file.
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },

    /// Run the benchmark suite.
    Benchmark {
        /// Benchmark size: small (10-50 vars), medium (50-200), large (200-500).
        #[arg(short, long, value_enum, default_value_t = BenchSize::Small)]
        size: BenchSize,

        /// Random seed.
        #[arg(short, long, default_value_t = 42)]
        seed: u64,
    },

    /// Launch the web dashboard.
    Dashboard {
        /// Port to listen on.
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BenchSize {
    /// Small benchmark: 10-50 variables.
    Small,
    /// Medium benchmark: 50-200 variables.
    Medium,
    /// Large benchmark: 200-500 variables.
    Large,
}

#[derive(Clone, Copy, ValueEnum)]
enum Method {
    /// Automatic method selection based on problem characteristics.
    Auto,
    /// Revised simplex method.
    Simplex,
    /// Interior-point method.
    Ipm,
    /// Branch-and-bound (for MIP).
    Bb,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize logging
    let log_level = if cli.verbose { "debug" } else { "info" };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(log_level)).init();

    match cli.command {
        Commands::Solve { file, method, time_limit, print_solution, output } => {
            cmd_solve(&file, method, time_limit, print_solution, output)?;
        }
        Commands::Validate { file } => {
            cmd_validate(&file)?;
        }
        Commands::Stats { file } => {
            cmd_stats(&file)?;
        }
        Commands::Benchmark { size, seed } => {
            cmd_benchmark(size, seed)?;
        }
        Commands::Dashboard { port } => {
            cmd_dashboard(port)?;
        }
    }

    Ok(())
}

fn cmd_solve(
    file: &PathBuf,
    method: Method,
    time_limit: u64,
    print_solution: bool,
    output: Option<PathBuf>,
) -> Result<()> {
    log::info!("Loading problem from: {}", file.display());

    let model = parse_mps(file)
        .with_context(|| format!("Failed to parse MPS file: {}", file.display()))?;

    log::info!(
        "Problem loaded: {} variables, {} constraints, {} non-zeros, {} integer vars",
        model.num_vars(),
        model.num_constraints(),
        model.num_nonzeros(),
        model.num_integer_vars()
    );

    let start = Instant::now();
    let solution = match method {
        Method::Auto => {
            if model.is_mip() {
                log::info!("Auto-selected: Branch-and-Bound (MIP detected)");
                let config = sovereign_milp::MilpConfig {
                    time_limit_secs: time_limit,
                    ..Default::default()
                };
                sovereign_milp::MilpSolver::new(model.clone(), config).solve()?
            } else {
                log::info!("Auto-selected: Revised Simplex (continuous LP)");
                sovereign_simplex::SimplexSolver::solve(&model)?
            }
        }
        Method::Simplex => {
            sovereign_simplex::SimplexSolver::solve(&model)?
        }
        Method::Ipm => {
            let config = sovereign_ipm::IpmConfig::default();
            sovereign_ipm::IpmSolver::new(model.clone(), config).solve()?
        }
        Method::Bb => {
            let config = sovereign_milp::MilpConfig {
                time_limit_secs: time_limit,
                ..Default::default()
            };
            sovereign_milp::MilpSolver::new(model.clone(), config).solve()?
        }
    };

    let elapsed = start.elapsed();

    // Print results
    println!();
    println!("═══════════════════════════════════════════════════════");
    println!("  Sovereign Solver — Solution Report");
    println!("═══════════════════════════════════════════════════════");
    println!("  Status:            {}", solution.status);
    println!("  Objective:         {:.6}", solution.objective_value);
    println!("  Iterations:        {}", solution.stats.simplex_iterations);
    println!("  B&B Nodes:         {}", solution.stats.bb_nodes_explored);
    println!("  Wall Time:         {:.3}s", elapsed.as_secs_f64());
    println!("═══════════════════════════════════════════════════════");

    if print_solution && !solution.variable_values.is_empty() {
        println!();
        println!("  Variable Values:");
        println!("  ─────────────────────────────────────");
        for (j, (var, &val)) in model.variables.iter().zip(solution.variable_values.iter()).enumerate() {
            if val.abs() > 1e-10 {
                println!("  x[{:4}] {:<20} = {:.6}", j, var.name, val);
            }
        }
    }

    // Write solution file
    if let Some(out_path) = output {
        let mut content = String::new();
        content.push_str(&format!("STATUS {}\n", solution.status));
        content.push_str(&format!("OBJVAL {:.10}\n", solution.objective_value));
        for (j, val) in solution.variable_values.iter().enumerate() {
            content.push_str(&format!("x{} {:.10}\n", j, val));
        }
        std::fs::write(&out_path, &content)
            .with_context(|| format!("Failed to write solution to {}", out_path.display()))?;
        println!("\n  Solution written to: {}", out_path.display());
    }

    Ok(())
}

fn cmd_validate(file: &PathBuf) -> Result<()> {
    log::info!("Validating: {}", file.display());

    let model = parse_mps(file)
        .with_context(|| format!("Failed to parse MPS file: {}", file.display()))?;

    model.validate()?;

    println!("✓ Problem file is valid.");
    println!("  Variables:   {}", model.num_vars());
    println!("  Constraints: {}", model.num_constraints());
    println!("  Non-zeros:   {}", model.num_nonzeros());
    println!("  Integer:     {}", model.num_integer_vars());
    println!("  Sense:       {:?}", model.objective.sense);

    Ok(())
}

fn cmd_stats(file: &PathBuf) -> Result<()> {
    let model = parse_mps(file)
        .with_context(|| format!("Failed to parse MPS file: {}", file.display()))?;

    println!("Problem Statistics: {}", file.display());
    println!("═══════════════════════════════════════");
    println!("  Rows (constraints):  {}", model.num_constraints());
    println!("  Columns (variables): {}", model.num_vars());
    println!("  Non-zeros:           {}", model.num_nonzeros());
    println!("  Integer variables:   {}", model.num_integer_vars());
    println!("  Binary variables:    {}", model.num_binary_vars());
    println!("  Objective sense:     {:?}", model.objective.sense);

    // Variable bound statistics
    let free_vars = model.variables.iter()
        .filter(|v| v.lower == f64::NEG_INFINITY && v.upper == f64::INFINITY)
        .count();
    let fixed_vars = model.variables.iter()
        .filter(|v| v.is_fixed())
        .count();
    let bounded_vars = model.variables.iter()
        .filter(|v| v.lower != f64::NEG_INFINITY && v.upper != f64::INFINITY && !v.is_fixed())
        .count();

    println!("  Free variables:      {}", free_vars);
    println!("  Fixed variables:     {}", fixed_vars);
    println!("  Bounded variables:   {}", bounded_vars);

    // Density
    let density = if model.num_vars() > 0 && model.num_constraints() > 0 {
        model.num_nonzeros() as f64 / (model.num_vars() as f64 * model.num_constraints() as f64)
    } else {
        0.0
    };
    println!("  Matrix density:      {:.4}%", density * 100.0);
    println!("═══════════════════════════════════════");

    Ok(())
}

fn cmd_benchmark(size: BenchSize, seed: u64) -> Result<()> {
    use benchmark::BenchmarkRunner;

    println!("Running Sovereign Benchmark Suite ({:?} size)\n", size);

    let mut problems = Vec::new();

    match size {
        BenchSize::Small => {
            problems.push(BenchmarkRunner::generate_random_lp(10, 8, 0.5, seed));
            problems.push(BenchmarkRunner::generate_random_lp(20, 15, 0.3, seed + 1));
            problems.push(BenchmarkRunner::generate_random_lp(50, 30, 0.2, seed + 2));
            problems.push(BenchmarkRunner::generate_knapsack(10, 0.4, seed + 3));
            problems.push(BenchmarkRunner::generate_knapsack(20, 0.5, seed + 4));
        }
        BenchSize::Medium => {
            problems.push(BenchmarkRunner::generate_random_lp(50, 30, 0.3, seed));
            problems.push(BenchmarkRunner::generate_random_lp(100, 60, 0.15, seed + 1));
            problems.push(BenchmarkRunner::generate_random_lp(200, 120, 0.1, seed + 2));
            problems.push(BenchmarkRunner::generate_knapsack(50, 0.4, seed + 3));
            problems.push(BenchmarkRunner::generate_knapsack(100, 0.5, seed + 4));
            problems.push(BenchmarkRunner::generate_assignment(10, seed + 5));
        }
        BenchSize::Large => {
            problems.push(BenchmarkRunner::generate_random_lp(200, 120, 0.1, seed));
            problems.push(BenchmarkRunner::generate_random_lp(300, 200, 0.05, seed + 1));
            problems.push(BenchmarkRunner::generate_random_lp(500, 300, 0.03, seed + 2));
            problems.push(BenchmarkRunner::generate_knapsack(100, 0.4, seed + 3));
            problems.push(BenchmarkRunner::generate_knapsack(200, 0.3, seed + 4));
            problems.push(BenchmarkRunner::generate_assignment(15, seed + 5));
            problems.push(BenchmarkRunner::generate_assignment(20, seed + 6));
        }
    }

    let results = BenchmarkRunner::run_suite(&problems);

    // Print detailed results
    println!("\nDetailed Results:");
    println!("─────────────────────────────────────────────────────────────────────");
    for r in &results {
        println!("  {:<30} {:<10} obj={:<14.6}  iters={:<8}  time={:.4}s",
            r.problem.name,
            r.status,
            r.objective,
            r.simplex_iterations,
            r.solve_time.as_secs_f64(),
        );
    }
    println!("─────────────────────────────────────────────────────────────────────");

    Ok(())
}

fn cmd_dashboard(port: u16) -> Result<()> {
    println!("Starting Sovereign Dashboard on http://localhost:{}", port);
    println!("Press Ctrl+C to stop.");

    // Try to find the dashboard binary in the same directory as this binary
    let current_exe = std::env::current_exe()?;
    let exe_dir = current_exe.parent().unwrap_or(&current_exe);
    let dashboard_path = exe_dir.join("sovereign-dashboard");

    let status = if dashboard_path.exists() {
        Command::new(&dashboard_path)
            .env("PORT", port.to_string())
            .status()
    } else {
        // Fallback: try cargo run
        Command::new("cargo")
            .args(["run", "--bin", "sovereign-dashboard"])
            .env("PORT", port.to_string())
            .status()
    };

    match status {
        Ok(s) => {
            if !s.success() {
                anyhow::bail!("Dashboard exited with status: {}", s);
            }
        }
        Err(e) => {
            anyhow::bail!("Failed to launch dashboard: {}", e);
        }
    }

    Ok(())
}
