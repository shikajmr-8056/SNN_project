"""Calibrated 4-microphone 360-degree near-field/far-field SRP-PHAT localizer with quality gating."""

from dataclasses import dataclass, field
import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import butter, sosfiltfilt

from acoustic_snn.utils.config import ARRAY_MIC_COORDS_M, SPEED_OF_SOUND


@dataclass
class LocalizationEstimate:
    azimuth_deg: float | None
    uncertainty_deg: float | None
    confidence: float
    channel_rms: list[float]
    peak_coherence: float
    steered_range_m: float | None = None
    peak_to_sidelobe: float = 0.0
    fit_agreement: float = 0.0
    pair_lags_us: list[float] = field(default_factory=list)


class ArrayLocalizer360:
    """
    Fast Parseval-equivalent, quality-weighted, bandpass-filtered, near-field + far-field
    360-degree SRP-PHAT localizer across all 6 pairs of a 4-microphone planar array.

    Azimuth convention matches SONAR dashboard (`angles.ts`):
      - 0 deg   = Front (+y)
      - 90 deg  = Right (+x)
      - 180 deg = Rear  (-y)
      - 270 deg = Left  (-x)
    """

    def __init__(
        self,
        mic_coords_m: tuple[tuple[float, float], ...] = ARRAY_MIC_COORDS_M,
        speed_of_sound: float = SPEED_OF_SOUND,
        freq_min_hz: float = 220.0,
        freq_max_hz: float = 6800.0,
        azimuth_step_deg: float = 1.0,
        candidate_ranges_m: tuple[float | None, ...] = (0.15, 0.40, None),
        min_confidence: float = 0.28,
        min_bandpass_rms: float = 2.5e-4,
    ):
        self.coords = np.asarray(mic_coords_m, dtype=np.float64)  # (4, 2)
        if self.coords.shape != (4, 2):
            raise ValueError(f"Expected (4, 2) microphone coordinates, got {self.coords.shape}")
        self.speed_of_sound = float(speed_of_sound)
        self.freq_min_hz = float(freq_min_hz)
        self.freq_max_hz = float(freq_max_hz)
        self.candidate_ranges_m = tuple(candidate_ranges_m)
        self.min_confidence = float(min_confidence)
        self.min_bandpass_rms = float(min_bandpass_rms)

        self.angles_deg = np.arange(0.0, 360.0, float(azimuth_step_deg), dtype=np.float64)
        rad = np.deg2rad(self.angles_deg)
        # u(theta) = (sin(theta), cos(theta)) -> 0=Front (+y), 90=Right (+x)
        unit_vecs = np.stack([np.sin(rad), np.cos(rad)], axis=1)  # (A, 2)

        self.pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        self.pair_dists_m = np.array(
            [float(np.linalg.norm(self.coords[i] - self.coords[j])) for i, j in self.pairs],
            dtype=np.float64,
        )

        # Build delay tensor tau_bank shape (R, 6, A):
        # positive tau_{ij} means mic j lags mic i (source is closer to mic i).
        taus_per_range: list[np.ndarray] = []
        pair_deltas = np.stack([self.coords[i] - self.coords[j] for i, j in self.pairs], axis=0)  # (6, 2)
        for rng_m in self.candidate_ranges_m:
            if rng_m is None:
                tau = (pair_deltas @ unit_vecs.T) / self.speed_of_sound  # (6, A)
            else:
                src_xy = float(rng_m) * unit_vecs  # (A, 2)
                d_to_mics = np.linalg.norm(src_xy[:, None, :] - self.coords[None, :, :], axis=2)  # (A, 4)
                tau = np.stack([(d_to_mics[:, j] - d_to_mics[:, i]) / self.speed_of_sound for i, j in self.pairs], axis=0)
            taus_per_range.append(tau)
        self.tau_bank = np.stack(taus_per_range, axis=0)  # (R, 6, A)

        self._bp_sos_sr: int | None = None
        self._bp_sos: np.ndarray | None = None
        self._mask_cache: dict[tuple[int, int], np.ndarray] = {}

    def _bandpass_filter(self, arr: np.ndarray, sample_rate: int) -> np.ndarray:
        """Remove DC offset and subsonic drift / out-of-band noise before localization."""
        ac = arr - np.mean(arr, axis=0, keepdims=True)
        hi = min(self.freq_max_hz, 0.45 * float(sample_rate))
        lo = min(self.freq_min_hz, 0.4 * hi)
        if ac.shape[0] < 32 or hi <= lo:
            return ac
        if self._bp_sos_sr != sample_rate or self._bp_sos is None:
            self._bp_sos = butter(4, [lo, hi], btype="band", fs=float(sample_rate), output="sos")
            self._bp_sos_sr = sample_rate
        return sosfiltfilt(self._bp_sos, ac, axis=0).astype(np.float32)

    def _freq_mask(self, n_fft: int, sample_rate: int) -> np.ndarray:
        key = (n_fft, sample_rate)
        cached = self._mask_cache.get(key)
        if cached is None:
            freqs = rfftfreq(n_fft, d=1.0 / float(sample_rate))
            cached = (freqs >= self.freq_min_hz) & (freqs <= min(self.freq_max_hz, 0.48 * sample_rate))
            self._mask_cache[key] = cached
        return cached

    @staticmethod
    def _parabolic_peak_offset(vec: np.ndarray, k: int) -> float:
        if 0 < k < (len(vec) - 1):
            denom = 2.0 * (float(vec[k - 1]) - 2.0 * float(vec[k]) + float(vec[k + 1]))
            if abs(denom) > 1e-12:
                delta = (float(vec[k - 1]) - float(vec[k + 1])) / denom
                return float(np.clip(delta, -0.5, 0.5))
        return 0.0

    def localize(self, audio_4ch: np.ndarray, sample_rate: int) -> LocalizationEstimate:
        """Estimate 360-degree azimuth, uncertainty, and confidence from `(N, 4)` array audio."""
        arr = np.asarray(audio_4ch, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Expected 4-channel audio shape (N, 4), got {arr.shape}")

        # 1. Remove DC offset & subsonic (<220 Hz) drift BEFORE active slice selection
        bp = self._bandpass_filter(arr, sample_rate)
        ch_rms = [float(np.sqrt(np.mean(np.square(bp[:, c])))) for c in range(4)]

        # 2. Pick most energetic 0.5 s bandpass slice to lock onto active alarm/siren bursts
        win_len = min(bp.shape[0], max(int(0.5 * sample_rate), 512))
        if bp.shape[0] > win_len:
            hop = max(win_len // 4, 256)
            best_off, best_e = 0, -1.0
            for off in range(0, bp.shape[0] - win_len + 1, hop):
                e = float(np.mean(np.square(bp[off : off + win_len])))
                if e > best_e:
                    best_e = e
                    best_off = off
            seg = bp[best_off : best_off + win_len]
        else:
            seg = bp

        seg_rms = [float(np.sqrt(np.mean(np.square(seg[:, c])))) for c in range(4)]
        if float(np.max(seg_rms)) < self.min_bandpass_rms:
            return LocalizationEstimate(
                azimuth_deg=None,
                uncertainty_deg=None,
                confidence=0.0,
                channel_rms=ch_rms,
                peak_coherence=0.0,
            )

        win = np.hanning(seg.shape[0]).astype(np.float32)[:, None]
        n_fft = int(2 ** np.ceil(np.log2(max(seg.shape[0], 512))))
        interp_factor = 4
        n_ifft = n_fft * interp_factor
        mask = self._freq_mask(n_fft, sample_rate)
        n_bins = max(int(np.sum(mask)), 1)

        specs = rfft(seg * win, n=n_fft, axis=0)  # (n_fft/2+1, 4)
        band_specs = specs[mask, :]

        # 3. Batched 6-pair PHAT & zero-padded 4x GCC-PHAT (sub-sample time-domain curves)
        idx_i = [i for i, _ in self.pairs]
        idx_j = [j for _, j in self.pairs]
        # conj(X_i) * X_j peaks at +tau in irfft when mic j lags mic i by +tau seconds
        cross_band = np.conj(band_specs[:, idx_i]) * band_specs[:, idx_j]  # (F, 6)
        mag_band = np.abs(cross_band)
        noise_floor = np.maximum(np.mean(mag_band, axis=0, keepdims=True) * 0.05, 1e-9)
        phat_band = cross_band / (mag_band + noise_floor)

        phat_padded = np.zeros((len(self.pairs), n_ifft // 2 + 1), dtype=np.complex64)
        phat_padded[:, np.where(mask)[0]] = phat_band.T
        # Scale by (n_ifft / n_bins / 2) so Peak == normalized Re(mean_f phat) in [-1, 1]
        cc_all = np.fft.fftshift(irfft(phat_padded, n=n_ifft, axis=1), axes=1) * (float(n_ifft) / float(2 * n_bins))
        mid = n_ifft // 2
        eff_sr = float(sample_rate * interp_factor)
        max_lag_bins = np.ceil((self.pair_dists_m / self.speed_of_sound) * eff_sr).astype(int) + interp_factor

        pair_weights = np.zeros(len(self.pairs), dtype=np.float64)
        pair_lags_sec = np.zeros(len(self.pairs), dtype=np.float64)

        n_ranges, _, n_angles = self.tau_bank.shape
        srp_bank = np.zeros((n_ranges, n_angles), dtype=np.float64)
        tau_min_sec = -float(mid) / eff_sr
        dt_sec = 1.0 / eff_sr

        # First compute quality weights per pair
        for p_idx, (i, j) in enumerate(self.pairs):
            cc = cc_all[p_idx]
            k_max = min(int(max_lag_bins[p_idx]), mid - 2)
            lo_idx, hi_idx = mid - k_max, mid + k_max + 1
            phys_win = cc[lo_idx:hi_idx]
            pk_rel = int(np.argmax(phys_win))
            pk_coh = float(phys_win[pk_rel])
            sub_offset = self._parabolic_peak_offset(phys_win, pk_rel)
            pair_lags_sec[p_idx] = (float(pk_rel - k_max) + sub_offset) / eff_sr

            unphys_left = float(np.max(cc[max(0, mid - k_max * 3) : lo_idx])) if lo_idx > 0 else 0.0
            unphys_right = float(np.max(cc[hi_idx : min(len(cc), mid + k_max * 3)])) if hi_idx < len(cc) else 0.0
            unphys_max = max(unphys_left, unphys_right)

            r_lo = min(seg_rms[i], seg_rms[j])
            r_hi = max(seg_rms[i], seg_rms[j], 1e-9)
            balance = float(np.sqrt(r_lo / r_hi))
            w = balance * float(np.clip(pk_coh, 0.02, 1.0))
            if unphys_max > 1.35 * max(pk_coh, 1e-4) and pk_coh < 0.14:
                w *= 0.2
            pair_weights[p_idx] = w

        w_sum = float(np.sum(pair_weights))
        if w_sum <= 1e-9:
            pair_weights[:] = 1.0
            w_sum = float(len(self.pairs))
        norm_weights = pair_weights / w_sum

        # 4. Fast vectorized lookup across near-field + far-field steering bank (R, A)
        for p_idx in range(len(self.pairs)):
            cc = cc_all[p_idx]
            f_idx = np.clip((self.tau_bank[:, p_idx, :] - tau_min_sec) / dt_sec, 0.0, float(n_ifft - 2))
            i0 = np.floor(f_idx).astype(int)
            frac = f_idx - i0
            vals = cc[i0] * (1.0 - frac) + cc[i0 + 1] * frac
            srp_bank += norm_weights[p_idx] * vals

        flat_best = int(np.argmax(srp_bank))
        best_r_idx, best_a_idx = divmod(flat_best, n_angles)
        srp_norm = srp_bank[best_r_idx]
        best_val = float(srp_norm[best_a_idx])
        mean_val = float(np.mean(srp_norm))
        std_val = float(np.std(srp_norm)) + 1e-6

        # 5. Evaluate angular spread (uncertainty) and mirror-peak / sidelobe ambiguity
        thresh = mean_val + 0.72 * max(best_val - mean_val, 1e-6)
        above = np.where(srp_norm >= thresh)[0]
        diffs = ((self.angles_deg[above] - self.angles_deg[best_a_idx] + 180.0) % 360.0) - 180.0
        half_width = float(np.max(np.abs(diffs))) if diffs.size > 0 else 45.0
        uncertainty_deg = float(np.clip(max(half_width, 3.0), 3.0, 90.0))

        ang_dist = np.abs(((self.angles_deg - self.angles_deg[best_a_idx] + 180.0) % 360.0) - 180.0)
        outside_mask = ang_dist >= 35.0
        sidelobe_val = float(np.max(srp_norm[outside_mask])) if np.any(outside_mask) else mean_val
        delta_side = max(best_val - sidelobe_val, 0.0)
        peak_to_sidelobe = best_val / max(sidelobe_val, 1e-4)

        expected_taus = self.tau_bank[best_r_idx, :, best_a_idx]
        tol_sec = 1.5 / float(sample_rate)
        fit_agreement = float(np.sum(norm_weights[np.abs(pair_lags_sec - expected_taus) <= tol_sec]))

        z_prom = (best_val - mean_val) / std_val
        conf = float(
            np.clip(
                0.40 * np.tanh(max(z_prom - 0.9, 0.0) / 3.0)
                + 0.30 * np.clip(best_val * 2.4, 0.0, 1.0)
                + 0.15 * np.clip(delta_side * 10.0, 0.0, 1.0)
                + 0.15 * fit_agreement,
                0.0,
                1.0,
            )
        )

        ambiguous = (
            conf < self.min_confidence
            or uncertainty_deg > 55.0
            or (delta_side < 0.015 and best_val < 0.25)
            or (fit_agreement < 0.45 and best_val < 0.25)
        )
        lags_us = [round(float(x * 1e6), 1) for x in pair_lags_sec]
        steered_r = self.candidate_ranges_m[best_r_idx]

        if ambiguous:
            return LocalizationEstimate(
                azimuth_deg=None,
                uncertainty_deg=None,
                confidence=round(conf, 3),
                channel_rms=ch_rms,
                peak_coherence=round(best_val, 4),
                steered_range_m=steered_r,
                peak_to_sidelobe=round(peak_to_sidelobe, 3),
                fit_agreement=round(fit_agreement, 3),
                pair_lags_us=lags_us,
            )

        return LocalizationEstimate(
            azimuth_deg=round(float(self.angles_deg[best_a_idx]), 1),
            uncertainty_deg=round(uncertainty_deg, 1),
            confidence=round(conf, 3),
            channel_rms=ch_rms,
            peak_coherence=round(best_val, 4),
            steered_range_m=steered_r,
            peak_to_sidelobe=round(peak_to_sidelobe, 3),
            fit_agreement=round(fit_agreement, 3),
            pair_lags_us=lags_us,
        )

    def beamform_mono(
        self,
        multichannel: np.ndarray,
        sample_rate: int,
        azimuth_deg: float | None = None,
        confidence: float = 0.0,
        range_m: float | None = 0.40,
    ) -> np.ndarray:
        """
        Produce a clean single-channel classification waveform from 4 synchronized mics:
          - If localized (`azimuth_deg` valid and `confidence >= min_confidence`), apply
            fractional delay-and-sum beamforming steered to `(azimuth_deg, range_m)` on
            DC-removed channels so target harmonics sum coherently without comb notches.
          - Otherwise select the cleanest non-clipped microphone channel by 220-6800 Hz energy.
        """
        arr = np.asarray(multichannel, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] < 32:
            return np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float32)

        ac = arr - np.mean(arr, axis=0, keepdims=True)
        if azimuth_deg is None or float(confidence) < self.min_confidence:
            bp = self._bandpass_filter(ac, sample_rate)
            bp_rms = np.sqrt(np.mean(bp ** 2, axis=0))
            peaks = np.max(np.abs(ac), axis=0)
            # Penalize heavily saturated channels near full-scale
            quality = bp_rms * np.where(peaks > 0.97, 0.25, 1.0)
            best_ch = int(np.argmax(quality))
            return np.ascontiguousarray(ac[:, best_ch], dtype=np.float32)

        rad = float(np.deg2rad(azimuth_deg))
        u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
        if range_m is None:
            dists = -(self.coords @ u)
        else:
            src_xy = float(range_m) * u
            dists = np.linalg.norm(self.coords - src_xy[None, :], axis=1)
        taus = (dists - np.mean(dists)) / self.speed_of_sound  # relative arrival delay per mic (s)

        n = ac.shape[0]
        freqs = rfftfreq(n, d=1.0 / float(sample_rate))
        spec = rfft(ac.astype(np.float64), axis=0)  # (F, 4)
        steer = np.exp(1j * 2.0 * np.pi * freqs[:, None] * taus[None, :])
        aligned = irfft(spec * steer, n=n, axis=0)

        # Quality-weight per channel (downweight any broken/clipped mic)
        peaks = np.max(np.abs(ac), axis=0)
        weights = np.where(peaks > 0.98, 0.1, 1.0)
        w_sum = float(np.sum(weights))
        beam = (aligned @ (weights / max(w_sum, 1e-6))).astype(np.float32)
        return np.clip(beam, -1.0, 1.0).astype(np.float32)
