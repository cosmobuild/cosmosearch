use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cosmosearch_core::{FileSource, Query, SharedReranker};
use cosmosearch_query::{Reader, ReaderOptions, SearchRequest};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

use super::rerank::fake;
use super::{Fixture, plugins};

type Numbers = BTreeMap<&'static str, u64>;

/// Keeps each span opened, by name, with the numbers recorded in it.
#[derive(Debug, Clone, Default)]
struct Spans(Arc<Mutex<Vec<(&'static str, Numbers)>>>);

impl Spans {
    fn named(&self, name: &str) -> Vec<Numbers> {
        let spans = self.0.lock().unwrap();
        spans
            .iter()
            .filter(|(span, _)| *span == name)
            .map(|(_, numbers)| numbers.clone())
            .collect()
    }
}

struct Recorder<'a>(&'a mut Numbers);

impl Visit for Recorder<'_> {
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name(), value);
    }

    fn record_debug(&mut self, _: &Field, _: &dyn fmt::Debug) {}
}

impl Subscriber for Spans {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut spans = self.0.lock().unwrap();
        spans.push((span.metadata().name(), Numbers::new()));
        Id::from_u64(u64::try_from(spans.len()).unwrap())
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        let mut spans = self.0.lock().unwrap();
        let at = usize::try_from(span.into_u64()).unwrap() - 1;
        let (_, numbers) = spans.get_mut(at).unwrap();
        values.record(&mut Recorder(numbers));
    }

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, _: &Event<'_>) {}

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

#[tokio::test]
async fn the_stages_of_a_search_have_spans_whose_reads_add_up_to_its_usage() {
    let f = Fixture::new().await;
    f.index(&[("docs/a.txt", b"refund policy text")]).await;
    let mut plugins = plugins();
    plugins.set_reranker(SharedReranker::new(fake()));
    let options = ReaderOptions::new()
        .refresh_interval(Duration::ZERO)
        .snippets(10);
    let reader = Reader::open(
        f.data.clone(),
        f.metadata.clone(),
        FileSource::HostNamed,
        plugins,
        options,
    )
    .await
    .unwrap();
    let spans = Spans::default();
    let guard = tracing::subscriber::set_default(spans.clone());
    let found = reader
        .search(&SearchRequest::new(Query::new("refund")))
        .await
        .unwrap();
    drop(guard);

    let mut total = Numbers::new();
    for stage in ["refresh", "lookup", "rerank", "passages"] {
        let [numbers] = spans.named(stage).try_into().unwrap();
        for (name, value) in numbers {
            *total.entry(name).or_default() += value;
        }
    }
    let usage = found.usage();
    assert!(total["requests"] > 0);
    assert_eq!(total["requests"], usage.object_reads());
    assert_eq!(total["bytes"], usage.bytes());
    assert_eq!(total["tokens"], usage.tokens());
}
