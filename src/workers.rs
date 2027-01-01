//! Bounded ordered multi-worker pipeline for streaming part encoding/decoding
//! backed by a lock-free `crossbeam-channel` MPMC work queue.

use crate::{
    codec::Scratch,
    error::{Error, Result},
};
use crossbeam_channel::bounded;
use std::{collections::BTreeMap, thread};

/// Processes independent work items in parallel across `workers` threads while
/// preserving exact input order on `emit`, bounding peak in-flight memory to
/// `workers` items, and reusing byte buffers without static slot affinity.
pub(crate) fn ordered<In, Out>(
    workers: usize,
    mut next: impl FnMut(&mut Vec<u8>) -> Result<Option<In>>,
    work: impl Fn(In, &mut Scratch, &mut Vec<u8>) -> Result<Out> + Sync,
    mut emit: impl FnMut(Out, &[u8]) -> Result<()>,
) -> Result<()>
where
    In: Send,
    Out: Send,
{
    if workers == 1 {
        let mut scratch = Scratch::default();
        let mut bytes = Vec::new();
        while let Some(input) = next(&mut bytes)? {
            let output = work(input, &mut scratch, &mut bytes)?;
            emit(output, &bytes)?;
        }
        return Ok(());
    }

    let work = &work;
    thread::scope(|scope| -> Result<()> {
        let (work_tx, work_rx) = bounded::<(usize, In, Vec<u8>)>(workers);
        let (done_tx, done_rx) = bounded::<(usize, Result<(Out, Vec<u8>)>)>(workers);
        let mut work_tx = Some(work_tx);

        for _ in 0..workers {
            let rx = work_rx.clone();
            let tx = done_tx.clone();
            scope.spawn(move || {
                let mut scratch = Scratch::default();
                while let Ok((seq, input, mut bytes)) = rx.recv() {
                    let result = work(input, &mut scratch, &mut bytes).map(|out| (out, bytes));
                    let ok = result.is_ok();
                    if tx.send((seq, result)).is_err() || !ok {
                        break;
                    }
                }
            });
        }
        drop(work_rx);
        drop(done_tx);

        let mut free_bufs: Vec<Vec<u8>> = (0..workers).map(|_| Vec::new()).collect();
        let mut pending: BTreeMap<usize, (Out, Vec<u8>)> = BTreeMap::new();
        let mut next_seq = 0usize;
        let mut emit_seq = 0usize;
        let mut in_flight = 0usize;
        let mut exhausted = false;

        loop {
            while !exhausted && let Some(mut buf) = free_bufs.pop() {
                match next(&mut buf) {
                    Ok(Some(input)) => {
                        let Some(tx) = work_tx.as_ref() else {
                            break;
                        };
                        if tx.send((next_seq, input, buf)).is_err() {
                            return Err(Error::corrupt("worker thread stopped unexpectedly"));
                        }
                        next_seq += 1;
                        in_flight += 1;
                    }
                    Ok(None) => {
                        exhausted = true;
                        work_tx = None;
                        break;
                    }
                    Err(err) => {
                        drop(work_tx);
                        drop(done_rx);
                        return Err(err);
                    }
                }
            }

            if in_flight == 0 {
                break;
            }

            let (seq, res) = done_rx
                .recv()
                .map_err(|_| Error::corrupt("worker thread disconnected"))?;
            in_flight -= 1;
            let item = match res {
                Ok(pair) => pair,
                Err(err) => {
                    drop(work_tx);
                    drop(done_rx);
                    return Err(err);
                }
            };
            pending.insert(seq, item);

            while let Some((output, buf)) = pending.remove(&emit_seq) {
                if let Err(err) = emit(output, &buf) {
                    drop(work_tx);
                    drop(done_rx);
                    return Err(err);
                }
                free_bufs.push(buf);
                emit_seq += 1;
            }
        }
        Ok(())
    })
}
