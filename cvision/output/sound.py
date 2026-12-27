"""
Oyun sesleri. Dosya kullanılmaz: dalgalar açılışta numpy ile üretilir (saf fonksiyonlar, test edilebilir).
Ses aygıtı açılamazsa Sounds sessizce hiçbir şey yapmaz.
"""

import math

import numpy as np
import pygame

WHOOSH, HIT, NEAR, CATCH, WIND = "whoosh", "hit", "near", "catch", "wind"
WIND_VOLUME = 0.25
WIND_FADE_MS = 600


def _noise(n, rate, low_hz, high_hz, seed):
    """Bant geçiren gürültü, tepe değeri 1. FFT ile üretildiği için başı sonuna eklenir (döngüde sıçramaz)."""
    rng = np.random.default_rng(seed)
    freq = np.fft.rfftfreq(n, 1.0 / rate)
    band = np.exp(-(np.log(np.maximum(freq, 1.0) / math.sqrt(low_hz * high_hz))
                    / (0.5 * math.log(high_hz / low_hz))) ** 2)
    wave = np.fft.irfft(band * np.exp(2j * np.pi * rng.random(len(freq))), n)
    return wave / np.abs(wave).max()


def _time(seconds, rate):
    return np.arange(int(seconds * rate)) / rate


def _envelope(t, attack_s, decay_s):
    """Hızlı yükselir, üstel söner; iki ucu da sıfırdır."""
    end = np.minimum(1.0, (t[-1] - t) / 0.02)
    return np.minimum(1.0, t / attack_s) * np.exp(-np.maximum(0.0, t - attack_s) / decay_s) * end


def _notes(rate, freqs, step_s, decay_s):
    t = _time(step_s * len(freqs) + 4 * decay_s, rate)
    wave = np.zeros_like(t)
    for i, f in enumerate(freqs):
        s = np.maximum(0.0, t - i * step_s)
        wave += np.sin(2 * np.pi * f * s) * np.exp(-s / decay_s) * np.minimum(1.0, s / 0.005)
    wave *= np.minimum(1.0, (t[-1] - t) / 0.02)
    return 0.5 * wave / np.abs(wave).max()


def whoosh(rate):
    t = _time(0.5, rate)
    k = t / t[-1]    # tizden pese kayar: yanından geçip uzaklaşan cisim
    mix = (1 - k) * _noise(len(t), rate, 700, 2800, 1) + k * _noise(len(t), rate, 200, 800, 2)
    return 0.8 * mix * _envelope(t, 0.03, 0.13)


def hit(rate):
    t = _time(0.6, rate)
    phase = 2 * np.pi * (50 * t + 90 * 0.08 * (1 - np.exp(-t / 0.08)))     # 140 Hz'den 50 Hz'e iner
    return (0.7 * np.sin(phase) + 0.3 * _noise(len(t), rate, 100, 1500, 3)) * _envelope(t, 0.004, 0.14)


def near(rate):
    return _notes(rate, (880.0, 1318.5), 0.06, 0.1)


def catch(rate):
    return _notes(rate, (659.3, 880.0, 1318.5), 0.09, 0.2)


def wind(rate):
    t = _time(6.0, rate)
    swell = 0.7 + 0.3 * np.sin(2 * np.pi * t / 6.0)     # tam bir devir: döngü eklemesi duyulmaz
    return swell * _noise(len(t), rate, 120, 600, 4)


SOUNDS = {WHOOSH: whoosh, HIT: hit, NEAR: near, CATCH: catch, WIND: wind}


def to_samples(wave):
    """:return: -1..1 tek kanallı dalganın (n, 2) int16 hali"""
    data = np.round(np.clip(wave, -1.0, 1.0) * 32767).astype(np.int16)
    return np.ascontiguousarray(np.repeat(data[:, None], 2, axis=1))


def pan(side):
    """:param side: -1 sol, 0 orta, +1 sağ. :return: (sol, sağ) ses düzeyi; toplam güç sabittir"""
    a = (side * 0.8 + 1.0) * math.pi / 4.0     # 0.8: karşı kulak tümüyle susmasın
    return math.cos(a), math.sin(a)


class Sounds:
    def __init__(self):
        self._sounds = {}
        self._wind_on = False
        try:
            if (pygame.mixer.get_init() or (0, 0, 0))[1:] != (-16, 2):
                pygame.mixer.quit()
                pygame.mixer.init(44100, -16, 2, 512, allowedchanges=0)
            rate = pygame.mixer.get_init()[0]
            self._sounds = {name: pygame.mixer.Sound(buffer=to_samples(make(rate)).tobytes())
                            for name, make in SOUNDS.items()}
            self._sounds[WIND].set_volume(WIND_VOLUME)
        except pygame.error as exc:
            print("[SES] Ses aygıtı açılamadı, oyun sessiz sürecek:", exc)

    def play(self, name, side=0.0):
        if not self._sounds:
            return
        channel = self._sounds[name].play()
        if channel is not None:      # bütün kanallar doluysa None
            channel.set_volume(*pan(side))

    def wind(self, on):
        """Rüzgâr döngüsünü açar/kapar; her karede çağrılabilir."""
        if not self._sounds or on == self._wind_on:
            return
        self._wind_on = on
        if on:
            self._sounds[WIND].play(loops=-1, fade_ms=WIND_FADE_MS)
        else:
            self._sounds[WIND].fadeout(WIND_FADE_MS)
