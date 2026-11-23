//! gc-monitor / gc-info occupancy (IPU SAFETY rules 2 and 7).
//!
//! Device ids follow `gc-info -l`: ids 0-7 are single IPUs and equal the gc-monitor `ID`
//! column. Ids 8-16 are multi-IPU devices whose member ids are listed under them. The
//! `IPU#` column is the chassis index and is never used as a lock key.

use std::fmt;
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    /// Attached device ids (the gc-monitor `ID` column of the attached-processes table).
    pub attached_ipu_ids: Vec<u8>,
    /// Attachment lines only, for logs. Hostnames and serials are not included.
    pub excerpt: String,
}

#[derive(Debug, PartialEq, Eq)]
pub struct GcMonError(pub &'static str);

impl fmt::Display for GcMonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gc-monitor: {}", self.0)
    }
}

impl std::error::Error for GcMonError {}

/// One gc-monitor run: whether the command succeeded and its stdout.
pub struct RawReport {
    pub ok: bool,
    pub text: String,
}

const SNAPSHOT_ATTEMPTS: u32 = 3;
const RETRY_DELAY: Duration = Duration::from_secs(2);
const RAW_DUMP_LINES: usize = 20;

pub fn snapshot() -> Result<Snapshot, GcMonError> {
    snapshot_with(run_gc_monitor, std::thread::sleep)
}

fn run_gc_monitor() -> Result<RawReport, GcMonError> {
    let output = Command::new("gc-monitor")
        .output()
        .map_err(|_| GcMonError("command unavailable"))?;
    Ok(RawReport {
        ok: output.status.success(),
        text: String::from_utf8_lossy(&output.stdout).into_owned(),
    })
}

/// Runs gc-monitor through `run`. Output whose attachment table cannot be read is retried up to
/// `SNAPSHOT_ATTEMPTS` times, `RETRY_DELAY` apart. It is never treated as idle: after the last
/// attempt the error is returned and the first raw lines are printed to stderr for diagnosis.
pub fn snapshot_with<R, S>(mut run: R, mut sleep: S) -> Result<Snapshot, GcMonError>
where
    R: FnMut() -> Result<RawReport, GcMonError>,
    S: FnMut(Duration),
{
    let mut attempt = 1;
    loop {
        let report = run()?;
        if !report.ok || !report.text.contains("has 8 reconfigurable IPUs") {
            return Err(GcMonError("failed or topology unavailable"));
        }
        match parse_attached_ipu_ids(&report.text) {
            Ok(attached_ipu_ids) => {
                let excerpt = report
                    .text
                    .lines()
                    .filter(|line| line.contains("ttached"))
                    .collect::<Vec<_>>()
                    .join("\n");
                return Ok(Snapshot {
                    attached_ipu_ids,
                    excerpt,
                });
            }
            Err(error) => {
                if attempt >= SNAPSHOT_ATTEMPTS {
                    eprintln!("ipu-guard: gc-monitor attachment table unreadable after {attempt} attempts; raw output:");
                    for line in report.text.lines().take(RAW_DUMP_LINES) {
                        eprintln!("ipu-guard: gc-monitor raw: {line}");
                    }
                    return Err(error);
                }
                attempt += 1;
                sleep(RETRY_DELAY);
            }
        }
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    use std::cell::Cell;

    const TOPOLOGY_ONLY: &str = "|  gc-monitor | Partition: ipuof [active] has 8 reconfigurable IPUs |\n";

    fn report(text: &str) -> Result<RawReport, GcMonError> {
        Ok(RawReport { ok: true, text: text.to_owned() })
    }

    #[test]
    fn empty_output_is_not_idle() {
        assert!(parse_attached_ipu_ids("").is_err());
    }

    #[test]
    fn truncated_attachment_table_is_not_idle() {
        let text = "Attached processes in partition ipuof\n| PID | Command |\n| 7 |";
        assert!(parse_attached_ipu_ids(text).is_err());
    }

    #[test]
    fn unreadable_table_retries_then_fails_closed() {
        let calls = Cell::new(0);
        let sleeps = Cell::new(0);
        let result = snapshot_with(
            || {
                calls.set(calls.get() + 1);
                report(TOPOLOGY_ONLY)
            },
            |_| sleeps.set(sleeps.get() + 1),
        );
        assert!(result.is_err());
        assert_eq!(calls.get(), 3);
        assert_eq!(sleeps.get(), 2);
    }

    #[test]
    fn transient_unreadable_output_recovers_on_retry() {
        let calls = Cell::new(0);
        let result = snapshot_with(
            || {
                calls.set(calls.get() + 1);
                if calls.get() < 3 {
                    report(TOPOLOGY_ONLY)
                } else {
                    report(&format!("{TOPOLOGY_ONLY}|  No attached processes in partition ipuof  |\n"))
                }
            },
            |_| {},
        );
        let snapshot = result.expect("retry should recover");
        assert!(snapshot.attached_ipu_ids.is_empty());
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn command_failure_is_not_retried() {
        let calls = Cell::new(0);
        let result = snapshot_with(
            || {
                calls.set(calls.get() + 1);
                Ok(RawReport { ok: false, text: String::new() })
            },
            |_| {},
        );
        assert!(result.is_err());
        assert_eq!(calls.get(), 1);
    }
}

/// Member single-IPU ids (0-7) of `device`, from `gc-info -l`. A single IPU is its own member.
pub fn device_members(device: u8) -> Result<Vec<u8>, GcMonError> {
    let output = Command::new("gc-info")
        .args(["-l"])
        .output()
        .map_err(|_| GcMonError("gc-info unavailable"))?;
    if !output.status.success() {
        return Err(GcMonError("gc-info listing failed"));
    }
    parse_device_members(&String::from_utf8_lossy(&output.stdout), device)
}

/// Parses `gc-info -l` text: `-+- Id: [N], target: [...]` starts a device block and
/// ` |--- Id: [M], ...` lines inside a `Multi IPU` block are its members.
pub fn parse_device_members(listing: &str, device: u8) -> Result<Vec<u8>, GcMonError> {
    if device > 16 {
        return Err(GcMonError("device id out of range"));
    }
    let mut in_block = false;
    let mut is_multi = false;
    let mut members: Vec<u8> = Vec::new();
    let mut found = false;
    for line in listing.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("-+- Id: [") {
            let id = leading_number(rest).ok_or(GcMonError("gc-info device row invalid"))?;
            in_block = id == device as u32;
            if in_block {
                found = true;
                is_multi = line.contains("Multi IPU");
                if !is_multi {
                    if device >= 8 {
                        return Err(GcMonError("gc-info device kind mismatch"));
                    }
                    return Ok(vec![device]);
                }
            }
            continue;
        }
        if in_block && trimmed.starts_with("|--- Id: [") {
            let id = leading_number(&trimmed["|--- Id: [".len()..])
                .ok_or(GcMonError("gc-info member row invalid"))?;
            if id >= 8 {
                return Err(GcMonError("gc-info member id out of range"));
            }
            members.push(id as u8);
        }
    }
    if !found || !is_multi || members.is_empty() {
        return Err(GcMonError("device not found in gc-info listing"));
    }
    members.sort_unstable();
    members.dedup();
    Ok(members)
}

fn leading_number(text: &str) -> Option<u32> {
    let digits: String = text.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Parses the attached-processes table. The device column is taken from the header cell
/// named `ID`; if that header is missing the layout is rejected (fail closed).
pub fn parse_attached_ipu_ids(output: &str) -> Result<Vec<u8>, GcMonError> {
    if output.contains("No attached processes") {
        if output.contains("Attached processes in partition") {
            return Err(GcMonError("attachment layout is contradictory"));
        }
        return Ok(Vec::new());
    }
    if !output.contains("Attached processes") {
        return Err(GcMonError("attachment status unavailable"));
    }
    let mut ids = Vec::new();
    let mut in_table = false;
    let mut id_column: Option<usize> = None;
    let mut rows = 0usize;
    for line in output.lines() {
        if line.contains("Attached processes") {
            in_table = true;
            id_column = None;
            continue;
        }
        let trimmed = line.trim();
        if !in_table || !trimmed.starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = trimmed.trim_matches('|').split('|').map(str::trim).collect();
        if id_column.is_none() {
            id_column = cells.iter().position(|c| *c == "ID");
            if id_column.is_none() {
                // Header row not yet seen; any table body row before it is not trusted.
                if cells.iter().any(|c| c.chars().all(|ch| ch.is_ascii_digit()) && !c.is_empty()) {
                    return Err(GcMonError("attachment header missing"));
                }
                continue;
            }
            continue;
        }
        let column = id_column.unwrap_or(0);
        let cell = cells.get(column).copied().unwrap_or("");
        if cell.is_empty() || !cell.chars().all(|ch| ch.is_ascii_digit()) {
            continue;
        }
        let id = cell
            .parse::<u8>()
            .ok()
            .filter(|id| *id < 8)
            .ok_or(GcMonError("attachment row invalid"))?;
        ids.push(id);
        rows += 1;
    }
    if rows == 0 {
        return Err(GcMonError("attachment rows missing"));
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real `gc-info -l` layout observed on main1 (2026-11-20), trimmed to the relevant rows.
    const GC_INFO: &str = "Graphcore device listing:
Partition: ipuof [active]
-+- Id: [0], target: [Fabric], IPU-M host: [172.20.1.11], IPU#: [3]
-+- Id: [3], target: [Fabric], IPU-M host: [172.20.1.11], IPU#: [0]
-+- Id: [4], target: [Fabric], IPU-M host: [172.20.1.12], IPU#: [3]
-+- Id: [8], target: [Multi IPU]
 |--- Id: [0], DNC Id: [0], IPU-M host: [172.20.1.11], IPU#: [3]
 |--- Id: [1], DNC Id: [1], IPU-M host: [172.20.1.11], IPU#: [2]
-+- Id: [9], target: [Multi IPU]
 |--- Id: [2], DNC Id: [0], IPU-M host: [172.20.1.11], IPU#: [1]
 |--- Id: [3], DNC Id: [1], IPU-M host: [172.20.1.11], IPU#: [0]
-+- Id: [14], target: [Multi IPU]
 |--- Id: [0], DNC Id: [0], IPU-M host: [172.20.1.11], IPU#: [3]
 |--- Id: [1], DNC Id: [1], IPU-M host: [172.20.1.11], IPU#: [2]
 |--- Id: [2], DNC Id: [2], IPU-M host: [172.20.1.11], IPU#: [1]
 |--- Id: [3], DNC Id: [3], IPU-M host: [172.20.1.11], IPU#: [0]
 |--- Id: [4], DNC Id: [4], IPU-M host: [172.20.1.12], IPU#: [3]
 |--- Id: [5], DNC Id: [5], IPU-M host: [172.20.1.12], IPU#: [2]
 |--- Id: [6], DNC Id: [6], IPU-M host: [172.20.1.12], IPU#: [1]
 |--- Id: [7], DNC Id: [7], IPU-M host: [172.20.1.12], IPU#: [0]
";

    #[test]
    fn single_device_is_its_own_member() {
        assert_eq!(parse_device_members(GC_INFO, 0), Ok(vec![0]));
        assert_eq!(parse_device_members(GC_INFO, 4), Ok(vec![4]));
    }

    #[test]
    fn multi_device_lists_all_member_ids() {
        assert_eq!(parse_device_members(GC_INFO, 8), Ok(vec![0, 1]));
        assert_eq!(parse_device_members(GC_INFO, 9), Ok(vec![2, 3]));
        assert_eq!(parse_device_members(GC_INFO, 14).map(|m| m.len()), Ok(8));
    }

    #[test]
    fn unknown_device_fails_closed() {
        assert!(parse_device_members(GC_INFO, 5).is_err());
        assert!(parse_device_members(GC_INFO, 17).is_err());
    }

    /// Attached-processes layout: the device column is named by its header `ID`, which is
    /// not the 5th column. This sample is synthetic (no attachment was observable on
    /// main1 at the time of writing) and exists to pin the header-driven rule.
    const ATTACHED: &str = "Attached processes in partition ipuof
| PID | User | Command | Time | ID | IPU# |
| 4242 | work | test | 00:01 | 5 | 2 |
| 4243 | work | test | 00:02 | 0 | 3 |
";

    #[test]
    fn attached_ids_come_from_header_id_column() {
        assert_eq!(parse_attached_ipu_ids(ATTACHED), Ok(vec![0, 5]));
    }

    #[test]
    fn attached_table_without_id_header_fails_closed() {
        let text = "Attached processes in partition ipuof\n| 4242 | work | 5 | 2 |\n";
        assert!(parse_attached_ipu_ids(text).is_err());
    }

    #[test]
    fn no_attached_processes_is_empty() {
        let text = "|  No attached processes in partition ipuof  |\n";
        assert_eq!(parse_attached_ipu_ids(text), Ok(vec![]));
    }

    #[test]
    fn contradictory_layout_fails_closed() {
        let text = "No attached processes\nAttached processes in partition x\n";
        assert!(parse_attached_ipu_ids(text).is_err());
    }
}

#[cfg(test)]
mod captured_fixture_tests {
    use super::*;

    /// Attached-processes table captured live on main1 while device 0 was held by
    /// `hold_attached_for_observation` (2026-11-20). The ID column is the 5th column.
    const CAPTURED_HOLD: &str = include_str!("../tests/fixtures/gcmon_attached_hold.txt");

    #[test]
    fn captured_table_reports_held_device_zero() {
        assert_eq!(parse_attached_ipu_ids(CAPTURED_HOLD), Ok(vec![0]));
    }
}
