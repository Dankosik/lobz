//! Bounded ordered multi-worker pipeline for streaming part encoding/decoding.

use crate::{
    codec::Scratch,
    error::{Error, Result},
};
use std::{
    collections::VecDeque,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
};

struct Slot<In, Out> {
    send: SyncSender<(In, Vec<u8>)>,
    done: Receiver<Result<(Out, Vec<u8>)>>,
}

/// Processes independent work items in parallel across `workers` threads while
/// preserving exact input order on `emit` and reusing byte buffers.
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
        let mut active = VecDeque::with_capacity(workers);
        let mut exhausted = false;
        for _ in 0..workers {
            let mut bytes = Vec::new();
            let Some(input) = next(&mut bytes)? else {
                exhausted = true;
                break;
            };
            let (send, rx) = sync_channel::<(In, Vec<u8>)>(0);
            let (tx, done) = sync_channel(1);
            scope.spawn(move || {
                let mut scratch = Scratch::default();
                while let Ok((input, mut bytes)) = rx.recv() {
                    let result = work(input, &mut scratch, &mut bytes).map(|out| (out, bytes));
                    let ok = result.is_ok();
                    if tx.send(result).is_err() || !ok {
                        break;
                    }
                }
            });
            send.send((input, bytes))
                .map_err(|_| Error::corrupt("worker thread stopped unexpectedly"))?;
            active.push_back(Slot { send, done });
        }
        while let Some(slot) = active.pop_front() {
            let (output, mut bytes) = slot
                .done
                .recv()
                .map_err(|_| Error::corrupt("worker thread disconnected"))??;
            emit(output, &bytes)?;
            if !exhausted {
                if let Some(input) = next(&mut bytes)? {
                    slot.send
                        .send((input, bytes))
                        .map_err(|_| Error::corrupt("worker thread stopped unexpectedly"))?;
                    active.push_back(slot);
                } else {
                    exhausted = true;
                }
            }
        }
        Ok(())
    })
}
