| model | config | accuracy | precision | recall | f1 | macro_f1 | invalid_rate | off_format_rate | sec_per_review_mean |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | supervised | 0.905 | 0.926 | 0.880 | 0.903 | 0.905 | 0.000 | 0.000 | 0.000 |
| TF-IDF + Linear SVM | supervised | 0.915 | 0.928 | 0.900 | 0.914 | 0.915 | 0.000 | 0.000 | 0.000 |
| BART-large-MNLI | zero-shot-nli | 0.885 | 0.914 | 0.850 | 0.881 | 0.885 | 0.000 | 0.000 | 0.146 |
| Llama3 8B Instruct | ZS | 0.935 | 0.948 | 0.920 | 0.934 | 0.935 | 0.000 | 0.000 | 0.322 |
| Llama3 8B Instruct | ZS-CTX | 0.945 | 0.949 | 0.940 | 0.945 | 0.945 | 0.000 | 0.000 | 0.327 |
| Llama3 8B Instruct | FS-R | 0.950 | 0.925 | 0.980 | 0.951 | 0.950 | 0.000 | 0.000 | 0.426 |
| Llama3 8B Instruct | FS-R-CTX | 0.955 | 0.925 | 0.990 | 0.957 | 0.955 | 0.000 | 0.000 | 0.318 |
| Llama3 8B Instruct | FS-H-CTX | 0.950 | 0.933 | 0.970 | 0.951 | 0.950 | 0.000 | 0.000 | 0.312 |
| Llama3 8B Instruct | COT-ZS-CTX | 0.940 | 0.940 | 0.940 | 0.940 | 0.940 | 0.000 | 0.000 | 1.472 |
| Llama3 8B Instruct | COT-FS-H-CTX | 0.925 | 0.897 | 0.960 | 0.928 | 0.925 | 0.000 | 0.000 | 1.496 |
| Mistral 7B Instruct | ZS | 0.770 | 1.000 | 0.540 | 0.701 | 0.757 | 0.000 | 0.000 | 0.482 |
| Mistral 7B Instruct | ZS-CTX | 0.905 | 0.976 | 0.830 | 0.897 | 0.909 | 0.010 | 0.010 | 0.363 |
| Mistral 7B Instruct | FS-R | 0.750 | 0.981 | 0.520 | 0.680 | 0.766 | 0.085 | 0.085 | 0.358 |
| Mistral 7B Instruct | FS-R-CTX | 0.850 | 0.950 | 0.760 | 0.844 | 0.876 | 0.065 | 0.065 | 0.364 |
| Mistral 7B Instruct | FS-H-CTX | 0.855 | 0.962 | 0.750 | 0.843 | 0.866 | 0.030 | 0.030 | 0.352 |
| Mistral 7B Instruct | COT-ZS-CTX | 0.665 | 1.000 | 0.400 | 0.571 | 0.656 | 0.045 | 0.045 | 1.316 |
| Mistral 7B Instruct | COT-FS-H-CTX | 0.565 | 0.952 | 0.400 | 0.563 | 0.615 | 0.195 | 0.195 | 1.587 |
