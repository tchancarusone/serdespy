# serdespy
A python library for system-level SerDes modelling and simulation

## Table of Contents
* [General Info](#general-information)
* [Features](#features)
* [Setup](#setup)
* [Examples](#examples)
* [Project Status](#project-status)

## General Information

Richard Barrie's undergraduate thesis project. University of Toronto, Engineering Science. ESC499 2021/2022. 
Supervisors: Tony Chan Causone, Ming Yang
Authors: Richard Barrie, Katherine Liang

## Features
Includes functions and classes for time-domain model of serdes system
- Channel Modelling
- TX FIR Filter
- TX Jitter
- Continuous-Time Linear Equalizer (CTLE)
- Feed-Forward Equalizer (FFE)
- Decision Feedback Equalizer (DFE)
- Maximum-Likelihood Sequence Estimation (MLSE)
- PRBS/PRQS generation
- Eye Diagram Plotter
- Bit Error Rate Checker
- Forward Error Correction with Reed-Solomon Codes

## Setup
Python 3.10+ required (tested on 3.10, 3.12 and 3.13 with NumPy 2).

Until the fixed release is on PyPI, install from GitHub:

`pip install git+https://github.com/tchancarusone/serdespy`

## Fast Reed-Solomon FEC
`sdp.RS_KR4()` and `sdp.RS_KP4()` return a vectorized codec for the IEEE 802.3 Clause 91
codes RS(528,514) and RS(544,514). Work in batches for Monte Carlo studies:

```python
kp4 = sdp.RS_KP4()
cw = kp4.encode_batch(msgs)                  # (B, 514) symbols -> (B, 544)
msgs_hat, ok, n_corrected = kp4.decode_batch(received)
```

`ok` is False for words the decoder detects as uncorrectable (they are passed through
unchanged). Because the code is linear, you can transmit the all-zeros codeword and decode
error patterns directly, which is fastest. `rs_encode` / `rs_decode` keep working as before.

## Testing
`pip install -e ".[test]"` then `pytest -m "not slow"` for unit tests, or `pytest` to also run every problem-set script end to end (about 3 minutes).

## Examples
The 'examples' directory contains some scripts and documentation on how to use serdespy. It contains 2 subdirectories:

- /problem_set
    - contains a problem set on wireline links "problem_set.pdf", and scripts that complete the problems using the serdespy package
    - files should be run in numerical order

- /example_channel
    - this directory contains a series of scripts that perform modelling and simulation on a model of a 100G PAM-4 copper channel from 4-port s-paramaters
    - instructions for downloading the s-paramater files and running the scripts are in the header of "1_channel.py"
    - files should be run in numerical order
