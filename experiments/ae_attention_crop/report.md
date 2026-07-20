# ae_attention AES Blind SCA

- domain: `crop`
- maps: `encoder_gradxinput, decoder_gradxinput, reconstruction_error, attention_energy`

## Figures

- `fig/importance_and_pois.png`
- per-map `fig/*_poi_on_waveform.png`
- per-map `fig/*_key_rank_summary.png`
- per-map `fig/joint_distribution_3d/<map>/`

## Map Summary

| map | exact rank0 | true-or-complement rank0 | selected m POIs | selected y POIs |
|---|---:|---:|---|---|
| `encoder_gradxinput` | 0/16 | 0/16 | `87, 107, 127, 147, 167, 227, 247, 305, 335, 355, 385, 445, 485, 525, 555, 577` | `1144, 1213, 1263, 1283, 1334, 1414, 1494, 1514, 1553, 1604, 1653, 1694, 1714, 1744, 1773, 1794` |
| `decoder_gradxinput` | 0/16 | 0/16 | `85, 131, 167, 191, 218, 239, 272, 305, 345, 378, 404, 445, 505, 525, 557, 578` | `1163, 1200, 1221, 1263, 1290, 1327, 1361, 1401, 1432, 1498, 1521, 1546, 1615, 1705, 1745, 1770` |
| `reconstruction_error` | 0/16 | 0/16 | `85, 131, 167, 191, 218, 239, 272, 305, 345, 383, 404, 445, 505, 525, 555, 578` | `1163, 1200, 1221, 1263, 1290, 1327, 1361, 1401, 1432, 1498, 1521, 1546, 1615, 1705, 1745, 1770` |
| `attention_energy` | 0/16 | 0/16 | `91, 129, 152, 181, 207, 231, 269, 290, 318, 370, 406, 427, 487, 508, 550, 570` | `1164, 1186, 1228, 1248, 1268, 1302, 1365, 1388, 1408, 1428, 1461, 1504, 1545, 1785, 1806, 1831` |

## Per Byte

| map | byte | m POI | y POI | true key | best key | true rank | complement rank | TC rank |
|---|---:|---:|---:|---|---|---:|---:|---:|
| `encoder_gradxinput` | 0 | 87 | 1144 | `0x2b` | `0xf6` | 236 | 4 | 4 |
| `encoder_gradxinput` | 1 | 107 | 1213 | `0x7e` | `0xe7` | 117 | 86 | 86 |
| `encoder_gradxinput` | 2 | 127 | 1263 | `0x15` | `0x8b` | 129 | 70 | 70 |
| `encoder_gradxinput` | 3 | 147 | 1283 | `0x16` | `0xb2` | 53 | 227 | 53 |
| `encoder_gradxinput` | 4 | 167 | 1334 | `0x28` | `0x32` | 74 | 142 | 74 |
| `encoder_gradxinput` | 5 | 227 | 1414 | `0xae` | `0x58` | 193 | 9 | 9 |
| `encoder_gradxinput` | 6 | 247 | 1494 | `0xd2` | `0xa7` | 85 | 206 | 85 |
| `encoder_gradxinput` | 7 | 305 | 1514 | `0xa6` | `0xd1` | 26 | 222 | 26 |
| `encoder_gradxinput` | 8 | 335 | 1553 | `0xab` | `0x03` | 20 | 125 | 20 |
| `encoder_gradxinput` | 9 | 355 | 1604 | `0xf7` | `0x0b` | 197 | 123 | 123 |
| `encoder_gradxinput` | 10 | 385 | 1653 | `0x15` | `0xb2` | 97 | 92 | 92 |
| `encoder_gradxinput` | 11 | 445 | 1694 | `0x88` | `0x7d` | 192 | 12 | 12 |
| `encoder_gradxinput` | 12 | 485 | 1714 | `0x09` | `0x72` | 244 | 11 | 11 |
| `encoder_gradxinput` | 13 | 525 | 1744 | `0xcf` | `0x31` | 225 | 136 | 136 |
| `encoder_gradxinput` | 14 | 555 | 1773 | `0x4f` | `0x48` | 37 | 244 | 37 |
| `encoder_gradxinput` | 15 | 577 | 1794 | `0x3c` | `0x92` | 12 | 199 | 12 |
| `decoder_gradxinput` | 0 | 85 | 1163 | `0x2b` | `0xf4` | 243 | 7 | 7 |
| `decoder_gradxinput` | 1 | 131 | 1200 | `0x7e` | `0x0f` | 182 | 46 | 46 |
| `decoder_gradxinput` | 2 | 167 | 1221 | `0x15` | `0x8d` | 105 | 128 | 105 |
| `decoder_gradxinput` | 3 | 191 | 1263 | `0x16` | `0xab` | 254 | 18 | 18 |
| `decoder_gradxinput` | 4 | 218 | 1290 | `0x28` | `0x21` | 162 | 208 | 162 |
| `decoder_gradxinput` | 5 | 239 | 1327 | `0xae` | `0xc9` | 71 | 115 | 71 |
| `decoder_gradxinput` | 6 | 272 | 1361 | `0xd2` | `0x0f` | 244 | 11 | 11 |
| `decoder_gradxinput` | 7 | 305 | 1401 | `0xa6` | `0x1d` | 241 | 21 | 21 |
| `decoder_gradxinput` | 8 | 345 | 1432 | `0xab` | `0x0f` | 105 | 176 | 105 |
| `decoder_gradxinput` | 9 | 378 | 1498 | `0xf7` | `0x0f` | 169 | 85 | 85 |
| `decoder_gradxinput` | 10 | 404 | 1521 | `0x15` | `0xf0` | 146 | 109 | 109 |
| `decoder_gradxinput` | 11 | 445 | 1546 | `0x88` | `0x85` | 139 | 207 | 139 |
| `decoder_gradxinput` | 12 | 505 | 1615 | `0x09` | `0xc6` | 150 | 251 | 150 |
| `decoder_gradxinput` | 13 | 525 | 1705 | `0xcf` | `0xdf` | 13 | 200 | 13 |
| `decoder_gradxinput` | 14 | 557 | 1745 | `0x4f` | `0x6b` | 10 | 245 | 10 |
| `decoder_gradxinput` | 15 | 578 | 1770 | `0x3c` | `0x6f` | 134 | 120 | 120 |
| `reconstruction_error` | 0 | 85 | 1163 | `0x2b` | `0xf4` | 243 | 7 | 7 |
| `reconstruction_error` | 1 | 131 | 1200 | `0x7e` | `0x0f` | 182 | 46 | 46 |
| `reconstruction_error` | 2 | 167 | 1221 | `0x15` | `0x8d` | 105 | 128 | 105 |
| `reconstruction_error` | 3 | 191 | 1263 | `0x16` | `0xab` | 254 | 18 | 18 |
| `reconstruction_error` | 4 | 218 | 1290 | `0x28` | `0x21` | 162 | 208 | 162 |
| `reconstruction_error` | 5 | 239 | 1327 | `0xae` | `0xc9` | 71 | 115 | 71 |
| `reconstruction_error` | 6 | 272 | 1361 | `0xd2` | `0x0f` | 244 | 11 | 11 |
| `reconstruction_error` | 7 | 305 | 1401 | `0xa6` | `0x1d` | 241 | 21 | 21 |
| `reconstruction_error` | 8 | 345 | 1432 | `0xab` | `0x0f` | 105 | 176 | 105 |
| `reconstruction_error` | 9 | 383 | 1498 | `0xf7` | `0xf6` | 45 | 152 | 45 |
| `reconstruction_error` | 10 | 404 | 1521 | `0x15` | `0xf0` | 146 | 109 | 109 |
| `reconstruction_error` | 11 | 445 | 1546 | `0x88` | `0x85` | 139 | 207 | 139 |
| `reconstruction_error` | 12 | 505 | 1615 | `0x09` | `0xc6` | 150 | 251 | 150 |
| `reconstruction_error` | 13 | 525 | 1705 | `0xcf` | `0xdf` | 13 | 200 | 13 |
| `reconstruction_error` | 14 | 555 | 1745 | `0x4f` | `0xbc` | 254 | 2 | 2 |
| `reconstruction_error` | 15 | 578 | 1770 | `0x3c` | `0x6f` | 134 | 120 | 120 |
| `attention_energy` | 0 | 91 | 1164 | `0x2b` | `0x0b` | 8 | 251 | 8 |
| `attention_energy` | 1 | 129 | 1186 | `0x7e` | `0x32` | 47 | 208 | 47 |
| `attention_energy` | 2 | 152 | 1228 | `0x15` | `0x0d` | 98 | 157 | 98 |
| `attention_energy` | 3 | 181 | 1248 | `0x16` | `0xf0` | 51 | 204 | 51 |
| `attention_energy` | 4 | 207 | 1268 | `0x28` | `0xc0` | 103 | 37 | 37 |
| `attention_energy` | 5 | 231 | 1302 | `0xae` | `0x1d` | 72 | 149 | 72 |
| `attention_energy` | 6 | 269 | 1365 | `0xd2` | `0xf0` | 11 | 245 | 11 |
| `attention_energy` | 7 | 290 | 1388 | `0xa6` | `0xc0` | 47 | 208 | 47 |
| `attention_energy` | 8 | 318 | 1408 | `0xab` | `0x0f` | 28 | 226 | 28 |
| `attention_energy` | 9 | 370 | 1428 | `0xf7` | `0xf0` | 84 | 171 | 84 |
| `attention_energy` | 10 | 406 | 1461 | `0x15` | `0x0f` | 54 | 201 | 54 |
| `attention_energy` | 11 | 427 | 1504 | `0x88` | `0x87` | 88 | 216 | 88 |
| `attention_energy` | 12 | 487 | 1545 | `0x09` | `0x1e` | 243 | 68 | 68 |
| `attention_energy` | 13 | 508 | 1785 | `0xcf` | `0xc8` | 196 | 134 | 134 |
| `attention_energy` | 14 | 550 | 1806 | `0x4f` | `0xf0` | 252 | 2 | 2 |
| `attention_energy` | 15 | 570 | 1831 | `0x3c` | `0xd9` | 127 | 87 | 87 |
