/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
//! Write-path locking (Java `LockProvider` / `TransactionManager`).
//!
//! Every write takes two short-lived critical sections:
//! 1. lock → generate instant time → create requested/inflight → unlock;
//!    the actual work (data files, MDT log files) runs unlocked.
//! 2. lock → generate completion time → complete the action (MDT
//!    deltacommit + data instant) → bookkeeping (marker cleanup, timeline
//!    archival) → unlock.
//!
//! Only [`InProcessLockProvider`] exists today (Java's single-writer default);
//! the trait is the seam for external providers (DynamoDB, ZK, ...) later. A
//! write refuses `hoodie.write.lock.provider` naming any other provider, and
//! `hoodie.write.concurrency.mode` other than `SINGLE_WRITER`.
//!
//! A table supports one writer handle at a time, in this process or any
//! other. The lock serializes instant minting and completion only. A second
//! writer is refused rather than resolved: each data write on table version 8
//! and later keeps a heartbeat, the eager rollback at write start does not
//! roll back an instant whose heartbeat is live, and each such write checks
//! the timeline again once its own fencing files are stored (see
//! [`crate::write::WriteFence`]). Compactions, of the table or of its metadata
//! table, take part in neither.

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, OnceLock};

use futures::future::BoxFuture;
use url::Url;

use crate::Result;
use crate::config::HudiConfigs;
use crate::config::table::HudiTableConfig;
use crate::error::CoreError;
use crate::storage::util::parse_uri;
use crate::table::Table;

const CONCURRENCY_MODE_KEY: &str = "hoodie.write.concurrency.mode";
const LOCK_PROVIDER_KEY: &str = "hoodie.write.lock.provider";
/// Java `InProcessLockProvider`, under its current and its pre-1.3.0 name.
const IN_PROCESS_LOCK_PROVIDERS: [&str; 2] = [
    "org.apache.hudi.core.transaction.lock.InProcessLockProvider",
    "org.apache.hudi.client.transaction.lock.InProcessLockProvider",
];

/// A held table lock; releases on drop.
pub struct LockLease {
    _inner: Box<dyn std::any::Any + Send>,
}

/// Java `LockProvider`: mutual exclusion for timeline-mutating critical
/// sections. Implementations must be safe to share across writes.
pub trait LockProvider: Send + Sync + std::fmt::Debug {
    /// Acquire the table lock, waiting as needed. The lease releases on drop.
    fn lock(&self) -> BoxFuture<'_, Result<LockLease>>;
}

/// Java `InProcessLockProvider`: one lock per table base path, shared across
/// all writers in this process.
#[derive(Debug)]
pub struct InProcessLockProvider {
    base_path: String,
}

impl InProcessLockProvider {
    /// A provider for the table at `base_path`. Providers for the same path share one lock,
    /// however the path is spelled: `/tmp/t`, `/tmp/t/` and `file:///tmp/t` are one table.
    pub fn new(base_path: impl Into<String>) -> Self {
        Self {
            base_path: canonical_base_path(base_path.into()),
        }
    }

    fn lock_for_base_path(&self) -> Arc<tokio::sync::Mutex<()>> {
        static LOCKS: OnceLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
            OnceLock::new();
        let registry = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = match registry.lock() {
            Ok(map) => map,
            // A poisoned registry only means another thread panicked while
            // inserting; the map itself is still usable.
            Err(poisoned) => poisoned.into_inner(),
        };
        map.entry(self.base_path.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }
}

impl LockProvider for InProcessLockProvider {
    fn lock(&self) -> BoxFuture<'_, Result<LockLease>> {
        let lock = self.lock_for_base_path();
        Box::pin(async move {
            let guard = lock.lock_owned().await;
            Ok(LockLease {
                _inner: Box::new(guard),
            })
        })
    }
}

/// One text for every spelling of `base_path`: the URL it resolves to, with the symbolic
/// links of a local directory followed, or `base_path` itself when it is not a valid URI.
fn canonical_base_path(base_path: String) -> String {
    let Ok(url) = parse_uri(&base_path) else {
        return base_path;
    };
    url.to_file_path()
        .ok()
        .and_then(|path| Url::from_file_path(std::fs::canonicalize(path).ok()?).ok())
        .unwrap_or(url)
        .to_string()
}

/// The table's key in every registry this process keeps per table. Handles opened with
/// different spellings of one base path get the same key.
pub(crate) fn table_key(table: &Table) -> String {
    let key = canonical_base_path(
        table
            .hudi_configs
            .get_or_default(HudiTableConfig::BasePath)
            .into(),
    );
    #[cfg(test)]
    if table.hudi_configs.contains(OTHER_PROCESS.0) {
        return format!("{key}#other-process");
    }
    key
}

/// The option that makes a test's handle stand for another process: it shares no per-table
/// registry with the handles opened without it.
#[cfg(test)]
pub(crate) const OTHER_PROCESS: (&str, &str) = ("hoodie.test.other.process", "true");

/// A count of the write instants this process has completed on the table,
/// moved under the table lock before and after each commit file is put. A
/// write reads it before it lists the timeline, and finds it moved on at its
/// own completion when another handle, such as a compaction running beside
/// it, completed an instant its listing may lack.
pub(crate) fn completed_write_count(table: &Table) -> Arc<AtomicU64> {
    static COUNTS: OnceLock<Mutex<HashMap<String, Arc<AtomicU64>>>> = OnceLock::new();
    let registry = COUNTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = registry
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    map.entry(table_key(table)).or_default().clone()
}

/// The lock provider for a table. Always in-process today; later this reads
/// `hoodie.write.lock.provider` to construct external providers.
pub(crate) fn lock_provider_for(table: &Table) -> Arc<dyn LockProvider> {
    Arc::new(InProcessLockProvider {
        base_path: table_key(table),
    })
}

/// Refuse lock and concurrency settings this writer cannot honor: it takes
/// only the in-process lock, and refuses a concurrent writer rather than
/// resolving the conflict. The mode is matched without regard to case, as
/// Java's `getWriteConcurrencyMode` does.
pub(crate) fn ensure_supported_concurrency(configs: &HudiConfigs) -> Result<()> {
    ensure_supported_concurrency_options(&configs.as_options())
}

/// [`ensure_supported_concurrency`] for options not yet resolved into configs,
/// such as those `Table::create` stores.
pub(crate) fn ensure_supported_concurrency_options(
    options: &std::collections::HashMap<String, String>,
) -> Result<()> {
    if let Some(mode) = options.get(CONCURRENCY_MODE_KEY)
        && !mode.eq_ignore_ascii_case("SINGLE_WRITER")
    {
        return Err(CoreError::Unsupported(format!(
            "{CONCURRENCY_MODE_KEY}={mode} is not supported: hudi-rs writes as a single \
             writer (SINGLE_WRITER)"
        )));
    }
    if let Some(provider) = options.get(LOCK_PROVIDER_KEY)
        && !IN_PROCESS_LOCK_PROVIDERS.contains(&provider.as_str())
    {
        return Err(CoreError::Unsupported(format!(
            "{LOCK_PROVIDER_KEY}={provider} is not supported: hudi-rs takes only the \
             in-process lock ({})",
            IN_PROCESS_LOCK_PROVIDERS[0]
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    #[tokio::test]
    async fn spellings_of_one_base_path_share_a_lock() {
        for (held, wanted, shared) in [
            ("/tmp/lock-a/t", "file:///tmp/lock-a/t", true),
            ("/tmp/lock-b/t", "/tmp/lock-b/t/", true),
            ("/tmp/lock-c/t", "/tmp/lock-c/x/../t", true),
            ("/tmp/lock d/t", "file:///tmp/lock%20d/t", true),
            ("s3://lock-e/t", "s3://lock-e/t/", true),
            ("/tmp/lock-f/t", "/tmp/lock-f/t2", false),
            ("s3://lock-g/t", "/lock-g/t", false),
        ] {
            let (held_by, wanted_by) = (
                InProcessLockProvider::new(held),
                InProcessLockProvider::new(wanted),
            );
            let lease = held_by.lock().await.unwrap();
            assert_eq!(
                wanted_by.lock().now_or_never().is_none(),
                shared,
                "{held} and {wanted}"
            );
            drop(lease);
            assert!(wanted_by.lock().now_or_never().is_some());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_symbolic_link_to_a_table_shares_its_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (table, link) = (dir.path().join("t"), dir.path().join("link"));
        std::fs::create_dir(&table).unwrap();
        std::os::unix::fs::symlink(&table, &link).unwrap();
        let provider = |path: &std::path::Path| InProcessLockProvider::new(path.to_str().unwrap());
        let _lease = provider(&table).lock().await.unwrap();
        assert!(provider(&link).lock().now_or_never().is_none());
    }
}
