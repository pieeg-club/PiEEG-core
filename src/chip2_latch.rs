//! Bounded-freshness sample latch for ADC chip 2 in 16-channel mode.
//!
//! On the 16-channel PiEEG shield, ADC chips 1 and 2 run on independent
//! internal oscillators (2.048 MHz, +/- 0.5% typical, +/- 2.2% max). Chip 2
//! conversions are latched on DRDY2 falling edges so chip 1 never blocks
//! waiting for chip 2.
//!
//! To prevent silent data loss (publishing frozen channels 9..16 when chip 2
//! fails SPI reads, produces corrupt status headers, or stops toggling DRDY2),
//! each latched sample enforces:
//! - immediate invalidation on read/header/event errors,
//! - at most 2 pairings per conversion (1 normal pairing + 1 bounded reuse
//!   when chip 1's oscillator laps chip 2's), and
//! - a sample-rate-scaled maximum age so stalled streams expire time-stale data.

use std::time::{Duration, Instant};

use crate::adc_config::effective_sample_rate;

/// 1 primary pairing + 1 extra frame when chip 1's oscillator laps chip 2's.
const MAX_PAIRINGS_PER_SAMPLE: u8 = 2;

#[derive(Clone, Copy)]
struct Entry {
    channels: [f64; 8],
    captured_at: Instant,
    pairings_left: u8,
}

pub struct Chip2Latch {
    entry: Option<Entry>,
    max_age: Duration,
}

impl Chip2Latch {
    pub fn new(sample_rate: u32) -> Self {
        let sps = effective_sample_rate(sample_rate) as u64;
        // 3 nominal conversion periods cover 1 normal period + 1 skew-reuse
        // period + margin, with a 2 ms floor for brief OS scheduling jitter
        // at 2-4 kSPS (still strictly bounded by MAX_PAIRINGS_PER_SAMPLE).
        let max_age_us = (3_000_000 / sps).max(2_000);
        Self {
            entry: None,
            max_age: Duration::from_micros(max_age_us),
        }
    }

    #[inline]
    pub fn store(&mut self, channels: [f64; 8], now: Instant) {
        self.entry = Some(Entry {
            channels,
            captured_at: now,
            pairings_left: MAX_PAIRINGS_PER_SAMPLE,
        });
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.entry = None;
    }

    #[inline]
    pub fn take_for_pairing(&mut self, now: Instant) -> Option<[f64; 8]> {
        let entry = self.entry.as_mut()?;
        if entry.pairings_left == 0
            || now.saturating_duration_since(entry.captured_at) > self.max_age
        {
            self.entry = None;
            return None;
        }
        let channels = entry.channels;
        entry.pairings_left -= 1;
        if entry.pairings_left == 0 {
            self.entry = None;
        }
        Some(channels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_A: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    const SAMPLE_B: [f64; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];

    #[test]
    fn empty_until_first_valid_sample() {
        let mut latch = Chip2Latch::new(250);
        assert_eq!(latch.take_for_pairing(Instant::now()), None);
    }

    #[test]
    fn allows_one_skew_reuse_then_expires() {
        let mut latch = Chip2Latch::new(250);
        let t0 = Instant::now();
        latch.store(SAMPLE_A, t0);

        // Primary pairing + 1 oscillator-skew reuse succeed within max_age.
        assert_eq!(
            latch.take_for_pairing(t0 + Duration::from_millis(1)),
            Some(SAMPLE_A)
        );
        assert_eq!(
            latch.take_for_pairing(t0 + Duration::from_millis(5)),
            Some(SAMPLE_A)
        );
        // Third consecutive pairing without a new DRDY2 edge is rejected.
        assert_eq!(latch.take_for_pairing(t0 + Duration::from_millis(9)), None);
    }

    #[test]
    fn invalidate_clears_previous_sample_immediately() {
        let mut latch = Chip2Latch::new(250);
        let t0 = Instant::now();
        latch.store(SAMPLE_A, t0);
        latch.invalidate();

        assert_eq!(latch.take_for_pairing(t0 + Duration::from_millis(1)), None);

        // Next valid conversion restores pairing cleanly.
        let t1 = t0 + Duration::from_millis(4);
        latch.store(SAMPLE_B, t1);
        assert_eq!(latch.take_for_pairing(t1), Some(SAMPLE_B));
    }

    #[test]
    fn rejects_time_stale_sample_even_before_reuse_limit() {
        let mut latch = Chip2Latch::new(1000); // 1 ms period -> 3 ms max_age
        let t0 = Instant::now();
        latch.store(SAMPLE_A, t0);

        assert_eq!(
            latch.take_for_pairing(t0 + Duration::from_micros(3_001)),
            None
        );
    }

    #[test]
    fn unknown_rate_uses_250_sps_fallback_age() {
        let mut latch = Chip2Latch::new(1234); // CONFIG1 falls back to 250 SPS -> 12 ms max_age
        let t0 = Instant::now();
        latch.store(SAMPLE_A, t0);

        assert_eq!(
            latch.take_for_pairing(t0 + Duration::from_millis(8)),
            Some(SAMPLE_A)
        );
    }
}
