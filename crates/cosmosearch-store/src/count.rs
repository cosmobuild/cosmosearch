use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use bytes::Bytes;
use cosmosearch_core::{ByteRange, ETag, Usage};
use futures_util::stream::BoxStream;

use crate::{ObjectInfo, ObjectKey, ReadStore, Result, WriteStore};

/// Counts reads and the bytes they returned. Clones count together.
#[derive(Debug, Clone, Default)]
pub struct ReadCount(Arc<Counts>);

#[derive(Debug, Default)]
struct Counts {
    reads: AtomicU64,
    bytes: AtomicU64,
}

impl ReadCount {
    /// Counts one read that returned `bytes` bytes.
    pub fn record(&self, bytes: usize) {
        self.0.reads.fetch_add(1, Ordering::Relaxed);
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.0.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// The reads counted so far.
    pub fn usage(&self) -> Usage {
        Usage::of_reads(
            self.0.reads.load(Ordering::Relaxed),
            self.0.bytes.load(Ordering::Relaxed),
        )
    }
}

/// A store counting each read, head and listing made through it as one read.
#[derive(Debug)]
pub(crate) struct Counting {
    pub(crate) inner: Arc<dyn WriteStore>,
    pub(crate) count: ReadCount,
}

#[async_trait]
impl ReadStore for Counting {
    async fn read_range(
        &self,
        key: &ObjectKey,
        range: ByteRange,
        expected: &ETag,
    ) -> Result<Bytes> {
        let read = self.inner.read_range(key, range, expected).await;
        self.count.record(read.as_ref().map_or(0, Bytes::len));
        read
    }

    async fn head(&self, key: &ObjectKey) -> Result<ObjectInfo> {
        self.count.record(0);
        self.inner.head(key).await
    }

    fn list<'a>(
        &'a self,
        prefix: Option<&'a ObjectKey>,
        after: Option<&'a ObjectKey>,
    ) -> BoxStream<'a, Result<ObjectInfo>> {
        self.count.record(0);
        self.inner.list(prefix, after)
    }
}

#[async_trait]
impl WriteStore for Counting {
    async fn get(&self, key: &ObjectKey) -> Result<Bytes> {
        let read = self.inner.get(key).await;
        self.count.record(read.as_ref().map_or(0, Bytes::len));
        read
    }

    async fn get_range(&self, key: &ObjectKey, range: ByteRange) -> Result<Bytes> {
        let read = self.inner.get_range(key, range).await;
        self.count.record(read.as_ref().map_or(0, Bytes::len));
        read
    }

    async fn put_create(&self, key: &ObjectKey, body: Bytes) -> Result<()> {
        self.inner.put_create(key, body).await
    }

    async fn put_overwrite(&self, key: &ObjectKey, body: Bytes) -> Result<()> {
        self.inner.put_overwrite(key, body).await
    }

    async fn delete(&self, key: &ObjectKey) -> Result<()> {
        self.inner.delete(key).await
    }
}
