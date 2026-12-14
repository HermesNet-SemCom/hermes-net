//! Pre-encryption outbound request scheduler backing [`super::driver::PortDriver`].
//!
//! Decouples queue policy (`Fifo` vs. `FreshnessLatestPerTask`) and multi-level priority
//! scheduling from cryptographic sealing and network I/O so stale state updates can be
//! overwritten **before** `send_seq` allocation, avoiding both wasted AEAD CPU and false
//! sequence-number loss gaps on the receiver.

use std::collections::{HashMap, VecDeque};

use crate::aois::OutboundQueuePolicy;
use crate::packet::FLAG_CRITICAL_CONTROL;
use crate::port::{OutboundRequest, SendTarget};

/// Result of scheduling an outbound request into [`OutboundScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EnqueueOutcome {
    /// `true` if an older queued non-critical update for the same `(target, task_id)` was overwritten.
    pub(super) superseded_stale: bool,
}

struct FreshnessEntry {
    req: OutboundRequest,
    /// Monotonic insertion sequence preserving FIFO tie-breaking within equal priority levels.
    insert_seq: u64,
}

/// Bounded pre-encryption scheduler managing both pre-handshake waiting requests and
/// writer-backpressure staging queues.
pub(super) struct OutboundScheduler {
    policy: OutboundQueuePolicy,
    max_capacity: usize,
    next_insert_seq: u64,
    /// Requests waiting for their target peer(s) to finish initial forward-secret handshake.
    pending_handshake: VecDeque<OutboundRequest>,
    /// High-priority `FLAG_CRITICAL_CONTROL` requests waiting for writer capacity (strict FIFO).
    ready_critical: VecDeque<OutboundRequest>,
    /// Latest non-critical payload per `(SendTarget, task_id)` under `FreshnessLatestPerTask`,
    /// dequeued in descending `priority` order with FIFO tie-breaking.
    ready_freshness_latest: HashMap<(SendTarget, u32), FreshnessEntry>,
    /// Legacy FIFO staging queue used under `OutboundQueuePolicy::Fifo`.
    ready_fifo: VecDeque<OutboundRequest>,
}

impl OutboundScheduler {
    pub(super) fn new(policy: OutboundQueuePolicy, max_capacity: usize) -> Self {
        Self {
            policy,
            max_capacity: max_capacity.max(16),
            next_insert_seq: 0,
            pending_handshake: VecDeque::new(),
            ready_critical: VecDeque::new(),
            ready_freshness_latest: HashMap::new(),
            ready_fifo: VecDeque::new(),
        }
    }

    #[inline]
    pub(super) fn has_ready(&self) -> bool {
        !self.ready_critical.is_empty()
            || !self.ready_freshness_latest.is_empty()
            || !self.ready_fifo.is_empty()
    }

    #[inline]
    pub(super) fn ready_backlog(&self) -> usize {
        self.ready_critical.len() + self.ready_freshness_latest.len() + self.ready_fifo.len()
    }

    /// Queues a request whose target peer(s) have not yet completed handshake.
    pub(super) fn push_pending_handshake(&mut self, req: OutboundRequest) -> EnqueueOutcome {
        let is_critical = (req.flags & FLAG_CRITICAL_CONTROL) != 0;
        if !is_critical && self.policy == OutboundQueuePolicy::FreshnessLatestPerTask {
            if let Some(existing) = self.pending_handshake.iter_mut().find(|q| {
                (q.flags & FLAG_CRITICAL_CONTROL) == 0
                    && q.target == req.target
                    && q.task_id == req.task_id
            }) {
                *existing = req;
                return EnqueueOutcome {
                    superseded_stale: true,
                };
            }
        }
        if self.pending_handshake.len() >= self.max_capacity {
            self.pending_handshake.pop_front();
        }
        self.pending_handshake.push_back(req);
        EnqueueOutcome {
            superseded_stale: false,
        }
    }

    /// Extracts all pre-handshake requests whose targets are now deliverable, preserving
    /// requests for peers whose handshakes are still in flight.
    pub(super) fn drain_deliverable_pending<F>(&mut self, mut can_deliver: F) -> Vec<OutboundRequest>
    where
        F: FnMut(&SendTarget) -> bool,
    {
        let mut ready = Vec::new();
        let count = self.pending_handshake.len();
        for _ in 0..count {
            let Some(req) = self.pending_handshake.pop_front() else {
                break;
            };
            if can_deliver(&req.target) {
                ready.push(req);
            } else {
                self.pending_handshake.push_back(req);
            }
        }
        ready
    }

    /// Enqueues a deliverable request when the outbound writer channel is currently saturated.
    pub(super) fn push_ready(&mut self, req: OutboundRequest) -> EnqueueOutcome {
        let is_critical = (req.flags & FLAG_CRITICAL_CONTROL) != 0;
        match self.policy {
            OutboundQueuePolicy::Fifo => {
                if self.ready_fifo.len() >= self.max_capacity {
                    self.ready_fifo.pop_front();
                }
                self.ready_fifo.push_back(req);
                EnqueueOutcome {
                    superseded_stale: false,
                }
            }
            OutboundQueuePolicy::FreshnessLatestPerTask => {
                if is_critical {
                    if self.ready_critical.len() >= self.max_capacity {
                        self.ready_critical.pop_front();
                    }
                    self.ready_critical.push_back(req);
                    EnqueueOutcome {
                        superseded_stale: false,
                    }
                } else {
                    let key = (req.target, req.task_id);
                    if let Some(existing) = self.ready_freshness_latest.get_mut(&key) {
                        existing.req = req;
                        EnqueueOutcome {
                            superseded_stale: true,
                        }
                    } else {
                        if self.ready_freshness_latest.len() >= self.max_capacity {
                            let victim = self
                                .ready_freshness_latest
                                .iter()
                                .min_by(|(_, a), (_, b)| {
                                    a.req
                                        .priority
                                        .cmp(&b.req.priority)
                                        .then_with(|| a.insert_seq.cmp(&b.insert_seq))
                                })
                                .map(|(k, e)| (*k, e.req.priority));
                            if let Some((victim_key, victim_prio)) = victim {
                                if victim_prio > req.priority {
                                    // Preserve higher-priority queued entries under saturation.
                                    return EnqueueOutcome {
                                        superseded_stale: false,
                                    };
                                }
                                self.ready_freshness_latest.remove(&victim_key);
                            }
                        }
                        let insert_seq = self.next_insert_seq;
                        self.next_insert_seq = self.next_insert_seq.wrapping_add(1);
                        self.ready_freshness_latest
                            .insert(key, FreshnessEntry { req, insert_seq });
                        EnqueueOutcome {
                            superseded_stale: false,
                        }
                    }
                }
            }
        }
    }

    /// Pops the highest-priority ready request:
    /// 1. `FLAG_CRITICAL_CONTROL` frames always preempt in strict FIFO order.
    /// 2. Under `FreshnessLatestPerTask`, non-critical frames dequeue in descending `priority`
    ///    order with FIFO tie-breaking within equal priority levels.
    /// 3. Under `Fifo`, frames dequeue in strict FIFO order.
    pub(super) fn pop_ready(&mut self) -> Option<OutboundRequest> {
        if let Some(crit) = self.ready_critical.pop_front() {
            return Some(crit);
        }
        if !self.ready_freshness_latest.is_empty() {
            let best_key = self
                .ready_freshness_latest
                .iter()
                .max_by(|(_, a), (_, b)| {
                    a.req
                        .priority
                        .cmp(&b.req.priority)
                        .then_with(|| b.insert_seq.cmp(&a.insert_seq))
                })
                .map(|(k, _)| *k);
            if let Some(key) = best_key {
                return self.ready_freshness_latest.remove(&key).map(|e| e.req);
            }
        }
        self.ready_fifo.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::SemanticPayload;
    use crate::port::DEFAULT_SEND_PRIORITY;

    fn token_req(
        target: SendTarget,
        task_id: u32,
        critical: bool,
        priority: u8,
        val: u32,
    ) -> OutboundRequest {
        OutboundRequest {
            target,
            task_id,
            flags: if critical { FLAG_CRITICAL_CONTROL } else { 0 },
            priority,
            payload: SemanticPayload::DiscreteTokens(vec![val]),
        }
    }

    #[test]
    fn freshness_scheduler_preempts_with_critical_and_overwrites_stale_per_task() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::FreshnessLatestPerTask, 16);

        assert!(
            !sched
                .push_ready(token_req(
                    SendTarget::Broadcast,
                    10,
                    false,
                    DEFAULT_SEND_PRIORITY,
                    1
                ))
                .superseded_stale
        );
        assert!(
            sched
                .push_ready(token_req(
                    SendTarget::Broadcast,
                    10,
                    false,
                    DEFAULT_SEND_PRIORITY,
                    2
                ))
                .superseded_stale
        );
        assert!(
            !sched
                .push_ready(token_req(
                    SendTarget::Broadcast,
                    20,
                    false,
                    DEFAULT_SEND_PRIORITY,
                    100
                ))
                .superseded_stale
        );
        assert!(
            !sched
                .push_ready(token_req(SendTarget::Broadcast, 10, true, 0, 999))
                .superseded_stale
        );
        assert_eq!(sched.ready_backlog(), 3);

        // Critical frame preempts all non-critical state streams regardless of numeric priority.
        let p0 = sched.pop_ready().unwrap();
        assert_eq!(p0.payload, SemanticPayload::DiscreteTokens(vec![999]));

        // Task 10 delivers only its freshest value (2, overwriting 1) and wins FIFO tie-break over task 20.
        let p1 = sched.pop_ready().unwrap();
        assert_eq!(p1.payload, SemanticPayload::DiscreteTokens(vec![2]));

        // Task 20 remains isolated and intact.
        let p2 = sched.pop_ready().unwrap();
        assert_eq!(p2.payload, SemanticPayload::DiscreteTokens(vec![100]));
        assert!(sched.pop_ready().is_none());
    }

    #[test]
    fn freshness_scheduler_orders_by_descending_priority_with_fifo_tie_break() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::FreshnessLatestPerTask, 16);

        // Enqueue low (50), medium A (128), high (220), medium B (128), and critical (even with prio 1)
        sched.push_ready(token_req(SendTarget::Broadcast, 1, false, 50, 1));
        sched.push_ready(token_req(SendTarget::Broadcast, 2, false, 128, 2));
        sched.push_ready(token_req(SendTarget::Broadcast, 3, false, 220, 3));
        sched.push_ready(token_req(SendTarget::Broadcast, 4, false, 128, 4));
        sched.push_ready(token_req(SendTarget::Broadcast, 5, true, 1, 5));

        // Update task 1 in-place with fresher payload at still-low priority 50
        assert!(
            sched
                .push_ready(token_req(SendTarget::Broadcast, 1, false, 50, 11))
                .superseded_stale
        );

        let order: Vec<u32> = std::iter::from_fn(|| sched.pop_ready())
            .map(|r| match r.payload {
                SemanticPayload::DiscreteTokens(v) => v[0],
                _ => unreachable!(),
            })
            .collect();
        // Expected: critical (5) -> high (3) -> medium A FIFO (2) -> medium B FIFO (4) -> low freshest (11)
        assert_eq!(order, vec![5, 3, 2, 4, 11]);
    }

    #[test]
    fn freshness_scheduler_enforces_max_capacity_evicting_lowest_priority_oldest() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::FreshnessLatestPerTask, 16);

        // Fill capacity (16 distinct tasks): tasks 0..4 at priority 50, tasks 4..16 at priority 200.
        for tid in 0..4u32 {
            sched.push_ready(token_req(SendTarget::Broadcast, tid, false, 50, tid));
        }
        for tid in 4..16u32 {
            sched.push_ready(token_req(SendTarget::Broadcast, tid, false, 200, tid));
        }
        assert_eq!(sched.ready_backlog(), 16);

        // Inserting a 17th task at priority 128 must keep backlog capped at 16 and evict oldest low (tid=0).
        sched.push_ready(token_req(SendTarget::Broadcast, 100, false, 128, 100));
        assert_eq!(sched.ready_backlog(), 16);

        // Inserting a lower-priority task (prio 10) while minimum in queue is 50 must NOT evict higher-priority entries.
        sched.push_ready(token_req(SendTarget::Broadcast, 200, false, 10, 200));
        assert_eq!(sched.ready_backlog(), 16);

        let drained: Vec<u32> = std::iter::from_fn(|| sched.pop_ready())
            .map(|r| r.task_id)
            .collect();
        assert_eq!(drained.len(), 16);
        assert!(!drained.contains(&0), "oldest lowest-priority task 0 should have been evicted");
        assert!(!drained.contains(&200), "sub-floor priority 10 task must not evict priority 50/200 tasks");
        assert!(drained.contains(&100), "priority 128 task must be admitted");
        assert!(drained.contains(&1), "newer priority 50 task 1 must remain");
    }

    #[test]
    fn selective_pending_drain_keeps_unready_peer_unicasts() {
        let mut sched = OutboundScheduler::new(OutboundQueuePolicy::Fifo, 16);
        let peer_a = [0xAA; 32];
        let peer_b = [0xBB; 32];

        sched.push_pending_handshake(token_req(
            SendTarget::Peer(peer_a),
            1,
            false,
            DEFAULT_SEND_PRIORITY,
            1,
        ));
        sched.push_pending_handshake(token_req(
            SendTarget::Peer(peer_b),
            1,
            false,
            DEFAULT_SEND_PRIORITY,
            2,
        ));

        let ready_a = sched.drain_deliverable_pending(|t| *t == SendTarget::Peer(peer_a));
        assert_eq!(ready_a.len(), 1);
        assert_eq!(ready_a[0].payload, SemanticPayload::DiscreteTokens(vec![1]));

        let ready_b = sched.drain_deliverable_pending(|t| *t == SendTarget::Peer(peer_b));
        assert_eq!(ready_b.len(), 1);
        assert_eq!(ready_b[0].payload, SemanticPayload::DiscreteTokens(vec![2]));
    }
}
