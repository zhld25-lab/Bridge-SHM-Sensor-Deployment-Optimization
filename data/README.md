# Data

Place the raw dataset archive here:

`data/raw/2xnn95rpb5-1.zip`

The pipeline reads the outer zip, loads the nested `SHM_Bridge_Modal.zip`, extracts `Yonghe_Modal_FDD.mat` in memory, and reads the MATLAB variable `freq_fdd`.

Generated files:

- `data/processed/bridge_modal_frequency_dataset.csv`
- `data/synthetic/simulated_bridge_sensor_network.csv`

Important limitation: the modal frequency data are real bridge SHM data, but the candidate sensor positions and topology are simulated because the dataset does not provide physical sensor coordinates.
