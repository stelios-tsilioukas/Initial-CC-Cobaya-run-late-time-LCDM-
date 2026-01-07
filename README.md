# cc_standard — Cosmic Chronometers with Cobaya

Late-time ΛCDM background constraints using Cosmic Chronometer (CC) data.

## Structure
- `data/`        : CC measurements and covariance
- `likelihoods/` : custom CC likelihood
- `theory/`      : LCDM background
- `yaml/`        : Cobaya configuration files
- `scripts/`     : helper utilities

## Run
```bash
cobaya-run yaml/cc_eval.yml
