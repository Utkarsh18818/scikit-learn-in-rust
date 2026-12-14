use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

const CURATED: &str = "docs/reliability/curated.json";
const REPORT: &str = "docs/benchmarks/report.json";
const DASHBOARD: &str = "docs/reliability/evidence.json";

#[derive(Clone, Debug, Deserialize)]
struct CuratedFile {
    estimators: Vec<CuratedEstimator>,
}

#[derive(Clone, Debug, Deserialize)]
struct CuratedEstimator {
    module: String,
    name: String,
    #[serde(default)]
    source: Vec<String>,
    #[serde(default)]
    tests: Vec<String>,
    #[serde(default)]
    theorems: Vec<TheoremRef>,
    #[serde(default)]
    benchmarks: Vec<BenchmarkRef>,
    #[serde(default)]
    checks: Vec<CheckRecord>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TheoremRef {
    path: String,
    name: String,
    scope: String,
}

#[derive(Clone, Debug, Deserialize)]
struct BenchmarkRef {
    case: String,
    report: Option<String>,
    revision: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CheckRecord {
    test: String,
    status: String,
    date: String,
    version: String,
    samples: u64,
    options: String,
    command: String,
    report: String,
}

#[derive(Clone, Debug, Deserialize)]
struct BenchmarkReport {
    quick: bool,
    unix_seconds: i64,
    system: String,
    reference: String,
    experiments: Vec<Experiment>,
}

#[derive(Clone, Debug, Deserialize)]
struct Experiment {
    case: String,
    model: String,
    name: String,
    train: u64,
    test: u64,
    features: u64,
    seed: u64,
    threads: u64,
    repeats: u64,
    parameters: String,
    dataset: Option<Dataset>,
    #[serde(default)]
    train_prefix: Option<u64>,
    #[serde(default)]
    batch_rows: Option<u64>,
    #[serde(default)]
    average: Option<bool>,
    prepare_ms: Option<f64>,
    rust: Measurements,
    python: Measurements,
    scores: Vec<Score>,
    comparison: Comparison,
}

#[derive(Clone, Debug, Deserialize)]
struct Dataset {
    id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Measurements {
    fit: Phase,
    inference: Phase,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Phase {
    median_ms: f64,
    peak_mib: f64,
    extra_mib: f64,
    #[serde(skip_serializing)]
    trials_ms: Vec<f64>,
}

impl Phase {
    fn validate(&self, repeats: u64) -> Result<()> {
        ensure!(
            self.trials_ms.len() as u64 == repeats
                && self.trials_ms.iter().all(|t| *t > 0.)
                && self.peak_mib > 0.
                && (0.0..=self.peak_mib).contains(&self.extra_mib),
            "missing trials or inconsistent peak and incremental memory"
        );
        let mut times = self.trials_ms.clone();
        times.sort_by(f64::total_cmp);
        let middle = (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.;
        ensure!(self.median_ms == middle, "median disagrees with raw trials");
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Score {
    name: String,
    higher_is_better: bool,
    rust: f64,
    python: f64,
    #[serde(default)]
    dummy: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Comparison {
    name: String,
    value: f64,
}

#[derive(Clone, Debug, Serialize)]
struct Dashboard {
    inventory_count: usize,
    imported_count: usize,
    unknown_count: usize,
    untested_count: usize,
    passed_count: usize,
    failed_count: usize,
    estimators: Vec<DashboardEstimator>,
}

#[derive(Clone, Debug, Serialize)]
struct DashboardEstimator {
    module: String,
    name: String,
    implementation: String,
    python: bool,
    status: &'static str,
    imported: bool,
    source: Vec<String>,
    tests: Vec<String>,
    theorems: Vec<TheoremRef>,
    checks: Vec<CheckRecord>,
    benchmarks: Vec<DashboardBenchmark>,
}

#[derive(Clone, Debug, Serialize)]
struct DashboardBenchmark {
    case: String,
    revision: Option<String>,
    model: String,
    dataset: String,
    train: u64,
    test: u64,
    features: u64,
    seed: u64,
    threads: u64,
    repeats: u64,
    train_prefix: Option<u64>,
    batch_rows: Option<u64>,
    average: Option<bool>,
    fetch: Option<String>,
    options: String,
    prepare_ms: Option<f64>,
    rust: Measurements,
    python: Measurements,
    scores: Vec<Score>,
    output_gap_name: String,
    output_gap: f64,
    date: String,
    system: String,
    reference: String,
    report: String,
    command: String,
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &str) -> Result<T> {
    serde_json::from_slice(&fs::read(repo_path(path)).with_context(|| format!("reading {path}"))?)
        .with_context(|| format!("parsing {path}"))
}

fn repo_path(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tools manifest is inside the repository")
        .join(path)
}

fn checked_path(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty()
            && !Path::new(path).is_absolute()
            && Path::new(path)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_))),
        "evidence path must be a repository-relative path without `..`: {path}"
    );
    let file = repo_path(path);
    ensure!(
        file.is_file()
            && file
                .canonicalize()?
                .starts_with(repo_path("").canonicalize()?),
        "missing or external evidence file: {path}"
    );
    Ok(())
}

fn mentions_identifier(contents: &str, name: &str) -> bool {
    contents.match_indices(name).any(|(start, _)| {
        let before = contents[..start].chars().next_back();
        let after = contents[start + name.len()..].chars().next();
        !before.is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            && !after.is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    })
}

fn benchmark_command(experiment: &Experiment) -> String {
    let mut command = format!(
        "cargo xtask benchmark {} --seed {} --threads {} --repeats {}",
        experiment.case, experiment.seed, experiment.threads, experiment.repeats
    );
    if let Some(rows) = experiment.train_prefix {
        command.push_str(&format!(" --train-rows {rows}"));
    }
    if let Some(rows) = experiment.batch_rows {
        command.push_str(&format!(" --batch-rows {rows}"));
    }
    if experiment.average == Some(true) {
        command.push_str(" --average");
    }
    if experiment.case == "susy" && experiment.features == 8 {
        command.push_str(" --low-level");
    }
    command
}

fn benchmark_report_path(reference: &BenchmarkRef) -> Result<&str> {
    let Some(path) = reference.report.as_deref() else {
        return Ok(REPORT);
    };
    let filename = path
        .strip_prefix("docs/reliability/runs/")
        .unwrap_or_default();
    ensure!(
        !filename.is_empty()
            && !filename.contains('/')
            && path.ends_with(".json")
            && Path::new(path)
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_))),
        "archived benchmark reports must be under docs/reliability/runs/: {path}"
    );
    checked_path(path)?;
    Ok(path)
}

fn iso_date(seconds: i64) -> String {
    // Civil date from days since the Unix epoch (Howard Hinnant's algorithm).
    let z = seconds.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 }.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

fn valid_date(date: &str) -> bool {
    if date.len() != 10
        || date.as_bytes()[4] != b'-'
        || date.as_bytes()[7] != b'-'
        || !date
            .bytes()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
    {
        return false;
    }
    let Ok(year) = date[..4].parse::<u32>() else {
        return false;
    };
    let Ok(month) = date[5..7].parse::<u32>() else {
        return false;
    };
    let Ok(day) = date[8..].parse::<u32>() else {
        return false;
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&day)
}

fn status(row: &CuratedEstimator) -> &'static str {
    // A different test passing later must not hide an unresolved failure.
    let mut latest = BTreeMap::<_, &CheckRecord>::new();
    for check in &row.checks {
        let key = (&check.command, &check.test);
        if latest
            .get(&key)
            .is_none_or(|previous| previous.date < check.date)
        {
            latest.insert(key, check);
        }
    }
    if latest.is_empty() {
        "untested"
    } else if latest.values().any(|check| check.status == "failed") {
        "failed"
    } else {
        "passed"
    }
}

fn build() -> Result<Dashboard> {
    let inventory = super::catalog::entries()?;
    let definitions = super::catalog::definitions()?;
    let curated: CuratedFile = read_json(CURATED)?;
    let report: BenchmarkReport = read_json(REPORT)?;
    ensure!(
        inventory.len() == 207,
        "expected the pinned 207 inventory paths"
    );
    ensure!(
        !report.system.trim().is_empty() && !report.reference.trim().is_empty(),
        "benchmark report must include both runtime versions"
    );
    let inventory_names: BTreeSet<_> = inventory
        .iter()
        .map(|e| (e.module.as_str(), e.name.as_str()))
        .collect();
    let mut curated_by_name = BTreeMap::new();
    for row in curated.estimators {
        ensure!(
            !row.source.is_empty()
                || !row.tests.is_empty()
                || !row.theorems.is_empty()
                || !row.benchmarks.is_empty()
                || !row.checks.is_empty(),
            "curated estimator has no evidence references: {}.{}",
            row.module,
            row.name
        );
        ensure!(
            inventory_names.contains(&(row.module.as_str(), row.name.as_str())),
            "curated estimator is not in docs/estimators.json: {}.{}",
            row.module,
            row.name
        );
        ensure!(
            curated_by_name
                .insert((row.module.clone(), row.name.clone()), row)
                .is_none(),
            "duplicate curated estimator"
        );
    }

    let mut rows = Vec::with_capacity(inventory.len());
    for entry in inventory {
        let key = (entry.module.clone(), entry.name.clone());
        let curated = curated_by_name.remove(&key);
        let imported = curated.is_some();
        let mut source = curated
            .as_ref()
            .map_or_else(Vec::new, |row| row.source.clone());
        if entry.source == "core" && source.is_empty() {
            source.push(
                definitions
                    .get(&entry.name)
                    .with_context(|| format!("missing definition for {}", entry.name))?
                    .clone(),
            );
        }
        let tests = curated
            .as_ref()
            .map_or_else(Vec::new, |row| row.tests.clone());
        let theorems = curated
            .as_ref()
            .map_or_else(Vec::new, |row| row.theorems.clone());
        let checks = curated
            .as_ref()
            .map_or_else(Vec::new, |row| row.checks.clone());
        let mut benchmarks = Vec::new();

        for path in source.iter().chain(tests.iter()) {
            checked_path(path)?;
            ensure!(
                mentions_identifier(&fs::read_to_string(repo_path(path))?, &entry.name),
                "reference does not mention {}: {path}",
                entry.name
            );
        }
        for theorem in &theorems {
            checked_path(&theorem.path)?;
            ensure!(
                !theorem.name.is_empty()
                    && !theorem.scope.trim().is_empty()
                    && fs::read_to_string(repo_path(&theorem.path))?
                        .lines()
                        .any(|line| {
                            line.trim_start()
                                .strip_prefix("theorem ")
                                .or_else(|| line.trim_start().strip_prefix("lemma "))
                                .and_then(|decl| decl.split_whitespace().next())
                                == Some(theorem.name.as_str())
                        }),
                "theorem reference not found in {}: {}",
                theorem.path,
                theorem.name
            );
        }
        let mut recorded = BTreeSet::new();
        for check in &checks {
            ensure!(
                recorded.insert((&check.command, &check.test, &check.date)),
                "ambiguous result for {} on {}",
                check.test,
                check.date
            );
            ensure!(
                matches!(check.status.as_str(), "passed" | "failed")
                    && valid_date(&check.date)
                    && !check.version.trim().is_empty()
                    && check.samples > 0
                    && !check.options.trim().is_empty()
                    && !check.command.trim().is_empty(),
                "check needs an explicit result, date, version, sample count, options and command"
            );
            ensure!(
                check.report.starts_with("docs/reliability/runs/")
                    && check.report.ends_with(".txt"),
                "check output must be an archived text log"
            );
            checked_path(&check.report)?;
            let outcome = if check.status == "passed" {
                "ok"
            } else {
                "FAILED"
            };
            let line = format!("test {} ... {outcome}", check.test);
            let log = fs::read_to_string(repo_path(&check.report))?;
            ensure!(
                log.lines().any(|row| row == line),
                "missing recorded result: {line}"
            );
            let mut found = false;
            for path in &tests {
                if let Some(suite) = path
                    .strip_prefix("benchmarks/tests/")
                    .and_then(|s| s.strip_suffix(".rs"))
                    && check.command == format!("cargo xtask reference {suite}")
                    && fs::read_to_string(repo_path(path))?
                        .contains(&format!("fn {}()", check.test))
                {
                    found = true;
                }
            }
            ensure!(
                found,
                "unknown reference test or reproduction command: {}",
                check.test
            );
        }
        if let Some(curated) = &curated {
            let mut seen = BTreeSet::new();
            for reference in &curated.benchmarks {
                let report_path = benchmark_report_path(reference)?;
                ensure!(
                    seen.insert((report_path, &reference.case)),
                    "duplicate run: {report_path} {}",
                    reference.case
                );
                if let Some(revision) = &reference.revision {
                    ensure!(
                        (7..=40).contains(&revision.len())
                            && revision.bytes().all(|c| c.is_ascii_hexdigit()),
                        "invalid revision: {revision}"
                    );
                }
                let report = if report_path == REPORT {
                    report.clone()
                } else {
                    read_json(report_path)?
                };
                ensure!(
                    !report.quick
                        && !report.system.trim().is_empty()
                        && !report.reference.trim().is_empty(),
                    "expected a full report with both runtime versions: {report_path}"
                );
                let cases: BTreeSet<_> = report
                    .experiments
                    .iter()
                    .map(|experiment| experiment.case.as_str())
                    .collect();
                ensure!(
                    cases.len() == report.experiments.len(),
                    "benchmark report contains duplicate case identifiers: {report_path}"
                );
                let experiment = report
                    .experiments
                    .iter()
                    .find(|item| item.case == reference.case)
                    .with_context(|| format!("unknown benchmark case: {}", reference.case))?;
                ensure!(
                    experiment.model == entry.name
                        && experiment.train > 0
                        && experiment.test > 0
                        && experiment.features > 0
                        && experiment.repeats > 0
                        && experiment.threads > 0
                        && !experiment.parameters.trim().is_empty()
                        && !experiment.scores.is_empty()
                        && experiment.scores.iter().all(|score| {
                            !score.name.trim().is_empty()
                                && score.rust.is_finite()
                                && score.python.is_finite()
                                && score.dummy.is_none_or(f64::is_finite)
                        })
                        && !experiment.comparison.name.trim().is_empty(),
                    "invalid dimensions, scores or model for {} in {report_path}",
                    entry.name
                );
                for engine in [&experiment.rust, &experiment.python] {
                    for phase in [&engine.fit, &engine.inference] {
                        phase
                            .validate(experiment.repeats)
                            .with_context(|| format!("{} in {report_path}", reference.case))?;
                    }
                }
                benchmarks.push(DashboardBenchmark {
                    case: experiment.case.clone(),
                    revision: reference.revision.clone(),
                    model: experiment.model.clone(),
                    dataset: experiment.name.clone(),
                    train: experiment.train,
                    test: experiment.test,
                    features: experiment.features,
                    seed: experiment.seed,
                    threads: experiment.threads,
                    repeats: experiment.repeats,
                    train_prefix: experiment.train_prefix,
                    batch_rows: experiment.batch_rows,
                    average: experiment.average,
                    fetch: experiment
                        .dataset
                        .as_ref()
                        .map(|data| format!("cargo xtask dataset fetch {}", data.id)),
                    options: experiment.parameters.clone(),
                    prepare_ms: experiment.prepare_ms,
                    rust: experiment.rust.clone(),
                    python: experiment.python.clone(),
                    scores: experiment.scores.clone(),
                    output_gap_name: experiment.comparison.name.clone(),
                    output_gap: experiment.comparison.value,
                    date: iso_date(report.unix_seconds),
                    system: report.system.clone(),
                    reference: report.reference.clone(),
                    report: report_path.into(),
                    command: benchmark_command(experiment),
                });
            }
        }
        let current_status = curated.as_ref().map_or("unknown", status);
        rows.push(DashboardEstimator {
            module: entry.module,
            name: entry.name,
            implementation: entry.source,
            python: entry.python,
            status: current_status,
            imported,
            source,
            tests,
            theorems,
            checks,
            benchmarks,
        });
    }
    ensure!(
        curated_by_name.is_empty(),
        "curated evidence was not consumed"
    );
    let count = |value: &str| rows.iter().filter(|row| row.status == value).count();
    Ok(Dashboard {
        inventory_count: rows.len(),
        imported_count: rows.iter().filter(|row| row.imported).count(),
        unknown_count: count("unknown"),
        untested_count: count("untested"),
        passed_count: count("passed"),
        failed_count: count("failed"),
        estimators: rows,
    })
}

fn verify_snapshot(saved: &str, generated: &str) -> Result<()> {
    ensure!(
        saved == generated,
        "{DASHBOARD} is stale; run `cargo xtask reliability --write`"
    );
    Ok(())
}

pub fn check(write: bool) -> Result<()> {
    let dashboard = build()?;
    let generated = serde_json::to_string_pretty(&dashboard)? + "\n";
    if write {
        fs::write(repo_path(DASHBOARD), generated)?;
        println!("Wrote {DASHBOARD}");
    } else {
        verify_snapshot(
            &fs::read_to_string(repo_path(DASHBOARD))
                .with_context(|| format!("reading {DASHBOARD}"))?,
            &generated,
        )?;
        println!(
            "{} paths · {} imported · {} unknown · {} untested · {} passed · {} failed",
            dashboard.inventory_count,
            dashboard.imported_count,
            dashboard.unknown_count,
            dashboard.untested_count,
            dashboard.passed_count,
            dashboard.failed_count
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_in_evidence_is_complete_and_referenceable() {
        let mut dashboard = build().unwrap();
        assert_eq!(dashboard.inventory_count, 207);
        assert_eq!(dashboard.unknown_count + dashboard.imported_count, 207);
        assert_eq!(
            dashboard.passed_count + dashboard.failed_count + dashboard.untested_count,
            dashboard.imported_count
        );
        let knn = dashboard
            .estimators
            .iter()
            .find(|row| row.name == "KNeighborsClassifier")
            .unwrap();
        assert!(
            knn.benchmarks.iter().any(|item| item.case == "mnist-knn"
                && item.train == 60_000
                && item.test == 10_000)
        );
        assert!(
            knn.theorems
                .iter()
                .any(|item| item.name == "panel_distance")
        );
        // A changed measurement must invalidate the saved page even when
        // no estimator or case name has changed.
        let saved = fs::read_to_string(repo_path(DASHBOARD)).unwrap();
        let snapshot = |d: &Dashboard| serde_json::to_string_pretty(d).unwrap() + "\n";
        verify_snapshot(&saved, &snapshot(&dashboard)).unwrap();
        let run = dashboard
            .estimators
            .iter_mut()
            .flat_map(|e| &mut e.benchmarks)
            .next()
            .unwrap();
        run.scores[0].rust += 1.;
        assert!(verify_snapshot(&saved, &snapshot(&dashboard)).is_err());
    }

    #[test]
    fn explicit_results_are_required_for_pass_or_fail() {
        let estimator = CuratedEstimator {
            module: "linear_model".into(),
            name: "Ridge".into(),
            source: vec![],
            tests: vec![],
            theorems: vec![],
            benchmarks: vec![],
            checks: vec![],
        };
        assert_eq!(status(&estimator), "untested");
        let mut with_result = CuratedEstimator {
            checks: vec![CheckRecord {
                test: "test".into(),
                status: "passed".into(),
                date: "2026-12-14".into(),
                version: "1".into(),
                samples: 1,
                options: "fixed".into(),
                command: "cargo test".into(),
                report: "report.json".into(),
            }],
            ..estimator
        };
        assert_eq!(status(&with_result), "passed");
        let mut failed = with_result.checks[0].clone();
        failed.status = "failed".into();
        failed.date = "2026-12-15".into();
        with_result.checks.insert(0, failed);
        assert_eq!(status(&with_result), "failed");
        let mut other = with_result.checks[1].clone();
        other.date = "2026-12-16".into();
        other.test = "unrelated".into();
        with_result.checks.push(other.clone());
        assert_eq!(status(&with_result), "failed");
        other.test = "test".into();
        with_result.checks.push(other);
        assert_eq!(status(&with_result), "passed");
    }

    #[test]
    fn benchmark_date_is_iso_8601() {
        assert_eq!(iso_date(1_797_219_191), "2026-12-14");
        assert!(valid_date("2024-02-29"));
        assert!(!valid_date("2025-02-29"));
        assert!(!valid_date("2026-13-14"));
    }

    #[test]
    fn references_cannot_escape_the_repository() {
        assert!(checked_path("../Cargo.toml").is_err());
        assert!(checked_path("docs/reliability/missing-evidence.json").is_err());
        assert!(checked_path("Cargo.toml").is_ok());
    }

    #[test]
    fn source_references_match_whole_estimator_identifiers() {
        assert!(mentions_identifier("Ridge::new()", "Ridge"));
        assert!(!mentions_identifier("RidgeCV::new()", "Ridge"));
    }

    #[test]
    fn benchmark_reports_are_defaulted_or_confined_to_run_archives() {
        assert_eq!(
            benchmark_report_path(&BenchmarkRef {
                case: "ridge".into(),
                report: None,
                revision: None,
            })
            .unwrap(),
            REPORT
        );
        assert!(
            benchmark_report_path(&BenchmarkRef {
                case: "ridge".into(),
                report: Some("docs/reliability/runs/../../report.json".into()),
                revision: None,
            })
            .is_err()
        );
        assert!(
            benchmark_report_path(&BenchmarkRef {
                case: "ridge".into(),
                report: Some("docs/reliability/runs/sub/report.json".into()),
                revision: None,
            })
            .is_err()
        );
    }

    #[test]
    fn reproduction_command_uses_job_fields() {
        let report: BenchmarkReport =
            read_json("docs/reliability/runs/susy-t4-100000.json").unwrap();
        let mut experiment = report.experiments.into_iter().next().unwrap();
        assert_eq!(
            benchmark_command(&experiment),
            "cargo xtask benchmark susy --seed 42 --threads 4 --repeats 3 --train-rows 100000 --batch-rows 8192"
        );
        experiment.average = Some(true);
        experiment.features = 8;
        assert!(
            benchmark_command(&experiment).ends_with("--batch-rows 8192 --average --low-level")
        );
        experiment.rust.fit.median_ms *= 2.;
        assert!(experiment.rust.fit.validate(experiment.repeats).is_err());
    }
}
