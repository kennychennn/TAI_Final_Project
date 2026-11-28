# Data provenance

The `raw/ElectricDevices/` files are from the UCR/UEA Time Series Classification Archive's [ElectricDevices dataset](https://www.timeseriesclassification.com/description.php?Dataset=ElectricDevices).

The project reads the official `ElectricDevices_TRAIN.txt` and `ElectricDevices_TEST.txt` split files. ARFF, `.ts`, archive, and combined text files are retained as downloaded alternatives and are not consumed by the current scripts. The series are univariate, length 96, and labeled with one of seven classes; the official split contains 8,926 training and 7,711 test cases.

Keep the raw files unchanged. Preprocessing and model inputs are handled by scripts in `src/`.
