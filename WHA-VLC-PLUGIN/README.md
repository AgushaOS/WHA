# Wavelet Hierarchical Audio 

**WHA (Wavelet Hierarchical Audio)** is an audio codec based on WPT (Wavelet Packet Transform), written in C++, with two main goals:
1) **High-speed audio compression** for music, voice and film audio
2) **An excellent speed-to-quality ratio**, delivering high audio quality at all available bitrates while being very fast to encode and decode.

There are two modes for encoding: **speed** and **quality**.
More details about both modes provided below.

## Codec Specifications

**WARNING:**
Both modes should be used only at 44.1 kHz. 48 kHz and anything else wasn't optimized, so result will be definitely worse!

**Quality mode:**
- Default mode for encoding
- Encoding speed is 4x time of Opus
- Decoding speed is 2x time of Opus
### ViSQOL Quality Benchmarks

| Bitrate | Average ViSQOL Score (MOS-LQO) |
| :--- | :---: |
| **128 kbps** | 4.70 |
| **96 kbps** | 4.60 |
| **64 kbps** | 4.50 |
| **32 kbps** | 4.35 |

> **Verification:** Results were verified via ACR-like subjective listening tests.



**Speed mode:**
- Not default mode for encoding
- Encoding speed is 6.5x time of Opus
- Decoding speed is 3.5x time of Opus
### ViSQOL Quality Benchmarks

| Bitrate | Average ViSQOL Score (MOS-LQO) |
| :--- | :---: |
| **128 kbps** | 4.70 |
| **96 kbps** | 4.55 |
| **64 kbps** | 4.45 |
| **32 kbps** | 4.20 |

> **Note:** These results are based on internal testing and have not yet been independently verified.

## Latency

Latency on quality mode is 80-100 ms (depends on block receiving algorithm)
Latency on speed mode is 40-60 ms (depens on block receiving algorithm)

## PEAQ, ViSQOL and all other perceptual evaluators
- gstPEAQ is better for 128 kbps and higher, but there are some tracks that are problematic for gstPEAQ to evaluate. But it is also normal for lower bitrates, but penalizes wavelet noise ALOT. Not recommended for general use.
- ViSQOL is better for bitrates lower than 128 kbps, but it is really bad for noisy audio (there some tracks, that are graded better in "speed mode" than in "quality mode" on 64 kbps. They've been tested, it isn't true). Recommended for general use.
- PQEvalAudio has worse correlation with reality than gstPEAQ, but there are tracks that are tested by it better. Not recommended for general use.
- gstPEAQ Advanced is worse of all above in terms of correlation with reality. Not recommended for general use.
- Zimtohrli penalizes wavelet noise by ALOT. Not recommended for general use.

## Comparing quality to other codecs
- Quality on all bitrates is better than Opus at mostly all music, voice and film data if to judge from tested files
- Quality on all bitrates is better than HQLC at mostly all music, voice and film data if to judge from tested files
- 64 kbps, in terms of quality, are comparable to 128+ kbps of MP3
- 96 kbps, in terms of quality, are comparable to 160+ kbps of MP3
- 128 kbps, in terms of quality, are comparable to 192+ kbps of MP3

It must be said, that codec was developed for complex music with many details, so anything simple like pure sinus, can sound awful on low bitrates. But castanets + guitar, or just castanets, or highly dynamic in time track, for example, will be much better. 

## Algorithm
**Quality mode:**
- Encoding:
  - Block complexity: **O(NlogN)** 
  - Block memory complexity: **O(N)**

- Decoding:
  - Block complexity: **O(NlogN)**
  - Block memory complexity: **O(N)**

**Speed mode:**
- Encoding:
  - Block complexity: **O(N)** 
  - Block memory complexity: **O(N)**

- Decoding:
  - Block complexity: **O(N)**
  - Block memory complexity: **O(N)**

Details will be published in papers about the codec.
N -- block size for audio

## Usage
**Compiling:**
For usage, it is better to compile before FFTW with AVX optimizations for full potential speed on quality mode.
```bash
//Compiling codec
./setup.sh
```
**Encoding:**
```bash
//Encoding quality mode
./code [input.wav] --bitrate [bitrate] (mods: --no-ms / --no-is / --no-sbr)

//Encoding speed mode
./code [input.wav] --speed --bitrate [bitrate] (mods: --no-ms / --no-is / --no-sbr)

// Both files will be written into [input].wha format
```
**Decoding:**
```bash
//Decoding (for both quality and speed mode)
./decode [input.wha] --output [output.wav] 
```
