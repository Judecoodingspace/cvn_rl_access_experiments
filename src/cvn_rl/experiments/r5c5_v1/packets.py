"""Packet identities, partial-service pieces and finite-window conservation."""
from collections import deque
import math

from .clock import microseconds


class Packets:
    def __init__(self, vehicles, size_bits=32000, capacity=10):
        if (type(vehicles) is not int or vehicles <= 0 or not math.isfinite(size_bits) or size_bits <= 0
                or type(capacity) is not int or capacity <= 0):
            raise ValueError("positive queue dimensions required")
        self.size_bits, self.capacity = float(size_bits), capacity
        self.queues = [deque() for _ in range(vehicles)]
        self.drop_counts = [0]*vehicles
        self.records, self.pieces = [], []

    def hol(self, vt):
        return self.queues[vt][0] if self.queues[vt] else None

    def arrive(self, vt, now_us):
        microseconds(now_us)
        row = dict(packet_id=len(self.records)+1, vt=vt, arrival_us=now_us,
                   original_bits=self.size_bits, remaining_bits=self.size_bits, served_bits=0.,
                   discarded_bits=0., mac_attempts=0, mac_retries=0, status="pending", first_tx_us=None,
                   completion_us=None, drop_us=None, drop_reason=None)
        self.records.append(row)
        if len(self.queues[vt]) >= self.capacity:
            self._discard(row, now_us, "overflow")
        else:
            self.queues[vt].append(row)
        return row

    def _discard(self, row, now_us, reason):
        self.drop_counts[row["vt"]] += 1
        row.update(status="dropped", drop_us=now_us, drop_reason=reason,
                   discarded_bits=row["remaining_bits"], remaining_bits=0.)

    def drop_hol(self, vt, packet_id, now_us, reason="mac_retry"):
        row = self.hol(vt)
        if row is None or row["packet_id"] != packet_id:
            raise ValueError("drop must identify current HOL")
        self.queues[vt].popleft()
        self._discard(row, now_us, reason)

    def serve(self, vt, rate_mbps, start_us, end_us, *, grant_id, channel):
        """Settle a frozen grant at its end; arrivals occur only at boundaries.

        Mbps * microseconds is bits. Piece completion rounds up to the next
        microsecond; the float bit ledger retains the unrounded allocation.
        """
        microseconds(start_us); microseconds(end_us)
        if end_us < start_us or not math.isfinite(rate_mbps) or rate_mbps < 0:
            raise ValueError("nonnegative finite service interval/rate required")
        left, elapsed_bits, served = rate_mbps * (end_us-start_us), 0., 0.
        while left > 0 and self.queues[vt]:
            row = self.hol(vt)
            if row["arrival_us"] > start_us:
                raise ValueError("grant cannot serve a future arrival")
            amount = min(left, row["remaining_bits"])
            piece_start = min(end_us, start_us + math.ceil(elapsed_bits/rate_mbps))
            elapsed_bits += amount
            piece_end = min(end_us, start_us + math.ceil(elapsed_bits/rate_mbps))
            if row["first_tx_us"] is None:
                row["first_tx_us"] = piece_start
            row["served_bits"] += amount
            row["remaining_bits"] -= amount
            self.pieces.append(dict(packet_id=row["packet_id"], vt=vt, grant_id=grant_id,
                channel=channel, start_us=piece_start, end_us=piece_end, bits=amount,
                grant_start_us=start_us, rate_mbps=rate_mbps,
                preceding_bits=elapsed_bits-amount, cumulative_bits=elapsed_bits))
            left -= amount; served += amount
            if row["remaining_bits"] == 0:
                row.update(status="completed", completion_us=piece_end)
                self.queues[vt].popleft()
        return served

    def summary(self, start_us, end_us):
        microseconds(start_us); microseconds(end_us)
        if end_us < start_us:
            raise ValueError("ordered scored interval required")
        served=discarded=remaining=original=cohort_bits=0.
        completed=all_drops=pending=cohort_count=cohort_completed=drops=cohort_pending=overflow=retry=0
        first_tx=[];completion=[]
        for r in self.records:
            served+=r['served_bits'];discarded+=r['discarded_bits'];remaining+=r['remaining_bits'];original+=r['original_bits']
            completed+=r['status']=='completed';all_drops+=r['status']=='dropped';pending+=r['status']=='pending'
            if start_us<=r['arrival_us']<end_us:
                cohort_count+=1;cohort_bits+=r['original_bits'];cohort_completed+=r['status']=='completed'
                drops+=r['status']=='dropped';cohort_pending+=r['status']=='pending'
                overflow+=r['drop_reason']=='overflow';retry+=r['drop_reason']=='mac_retry'
                if r['first_tx_us'] is not None:first_tx.append(r['first_tx_us']-r['arrival_us'])
                if r['status']=='completed':completion.append(r['completion_us']-r['arrival_us'])
        if not math.isclose(original, served+discarded+remaining, abs_tol=1e-6, rel_tol=1e-12):
            raise AssertionError("bit conservation failed")
        if len(self.records) != completed+all_drops+pending:
            raise AssertionError("packet conservation failed")
        # Pieces can cross a scored boundary; assume uniform rate within each piece.
        # Rounded event times can coincide for tiny/high-rate pieces. Use analytic
        # bit offsets for window accounting, rather than losing those bits.
        window_bits = sum(max(0.,min(p["cumulative_bits"],(end_us-p["grant_start_us"])*p["rate_mbps"])-
                                  max(p["preceding_bits"],(start_us-p["grant_start_us"])*p["rate_mbps"]))
                          for p in self.pieces)
        return dict(generated=len(self.records), completed=completed, dropped=all_drops, pending=pending,
            generated_bits=original, served_bits=served, discarded_bits=discarded, remaining_bits=remaining,
            packet_conservation_passed=True, bit_conservation_passed=True,
            cohort_packets=cohort_count, cohort_completed=cohort_completed,
            cohort_dropped=drops, cohort_right_censored=cohort_pending,
            cohort_overflow=overflow,cohort_mac_retry=retry,
            cohort_plr=drops/cohort_count if cohort_count else None, window_served_bits=window_bits,
            cohort_unfinished_ratio=cohort_pending/cohort_count if cohort_count else None,
            window_offered_mbps=cohort_bits/(end_us-start_us) if end_us>start_us else None,
            window_goodput_mbps=window_bits/(end_us-start_us) if end_us>start_us else None,
            first_tx_latencies_us=first_tx,completion_latencies_us=completion)
