"""Balance audible phrases using constant LMMS faders."""

import numpy as np

from ..util import SR


def _levels(wave):
    """Short-term weighted level and prominence of the strongest partials."""
    n = int(SR * 0.1)
    frames = wave[: len(wave) // n * n].reshape(-1, n, 2)
    hz = np.fft.rfftfreq(n, 1 / SR)
    weight = hz**2 / (hz**2 + 70**2) * (1 + 1.5 * hz**2 / (hz**2 + 1900**2))
    # Amplitudes use both channels. Opposite pans must not cancel.
    spec = np.abs(np.fft.rfft(frames * np.hanning(n)[None, :, None], axis=1)) ** 2
    power = spec.sum(2) * weight
    return np.sqrt(power.sum(1)), np.sqrt(power.max(1))


def _difference(target, actual, mask):
    """Compare typical and loud moments, independent of exact event alignment."""
    a = np.percentile(target[mask], [55, 93])
    b = np.percentile(actual[mask], [55, 93])
    return float(np.array([0.35, 0.65]) @ (20 * np.log10((a + 1e-7) / (b + 1e-7))))


def balance(lines, solo, targets, gains):
    """Avoid letting a narrow synth or an isolated loud vowel dominate the mix."""
    roles = list(dict.fromkeys(line.role for line in lines))
    if len(roles) < 2:
        return gains
    groups = {role: [i for i, line in enumerate(lines) if line.role == role] for role in roles}
    desired = {role: _levels(targets[role]) for role in groups}
    prints = {role: sum(solo[i] * gains[i] for i in ids) for role, ids in groups.items()}
    heard = {role: _levels(x) for role, x in prints.items()}

    def norm(table):
        return np.sqrt(sum(np.mean(level**2) for level, _ in table.values()))

    scale = norm(heard) / max(norm(desired), 1e-8)
    result = gains.copy()
    # A synth holds the pitch continuously where a singer leaves gaps
    # between vowels. In a dense arrangement, prefer an audible backing.
    backing = np.sqrt(sum(pair[0] ** 2 for role, pair in desired.items() if role != "vocals"))
    for role, ids in groups.items():
        target, peak = (a * scale for a in desired[role])
        level, _ = heard[role]
        mask = (target > target.max() * 0.13) & (level > level.max() * 0.1)
        if mask.sum() < 6:
            continue
        delta = _difference(target, level, mask)
        trim = np.clip(0.74 * delta, -3.5, 2.5)
        if role == "vocals":
            # Individual vowels come from different synths. Keep their loud
            # ends consistent and avoid a piercing lead over a dense backing.
            support = np.median(backing[mask] * scale / target[mask])
            density = np.clip(support, 0, 1)
            melody_trim = 5.6 * density
            for i in ids:
                if lines[i].name == "Breath":
                    result[i] *= 10 ** (-2.2 * density / 20)
                    continue
                part, harmonic = _levels(solo[i] * gains[i])
                active = mask & (part > 0.45 * level)
                if active.sum() < 4:
                    result[i] *= 10 ** ((min(trim, 0) - melody_trim) / 20)
                    continue
                relative = _difference(target, level, active)
                single = _difference(peak, harmonic, active)
                change = 0.42 * trim + 0.5 * relative + 0.55 * min(0, single - relative)
                result[i] *= 10 ** ((np.clip(change, -4.0, 1.4) - melody_trim) / 20)
        else:
            result[ids] *= 10 ** (trim / 20)
            # Snare and clap share the same transients. Limit extra broadband
            # noise on top of a pitched drum, keeping exposed claps intact.
            if role == "drums":
                named = {lines[i].name: i for i in ids}
                if "Clap" in named and "Snare" in named:
                    clap, snare = named["Clap"], named["Snare"]
                    noise = _levels(solo[clap] * gains[clap])[0]
                    shell = _levels(solo[snare] * gains[snare])[0]
                    loud = noise > 0.2 * noise.max()
                    if loud.any():
                        overlap = np.mean(shell[loud] > 0.15 * shell.max())
                        result[clap] *= 10 ** (-3.5 * overlap / 20)
            if role == "bass":
                # Weighting discounts the deep fundamental. Cross-check the
                # bass against its physical level before moving the fader.
                ratio = scale * np.std(targets[role]) / max(np.std(prints[role]), 1e-8)
                result[ids] *= np.clip(ratio, 0.92, 1.16) ** 0.6
    return result
