# Registration

The rules of this study were recorded in 21 dated documents between 10 and 13 December 2026: the base criteria, addenda 1a to 1f and 2 with their errata, and one written decision. They are internal working documents in Chinese and are not part of this repository. [ARCHIVE.md](../ARCHIVE.md#registered-rules) summarises the rules in English, and the table below fixes the content of every document by its SHA-256.

Each document was copied to the compute server, from addendum 1a on as a read-only file. From 13 December the SHA-256 was also sent to an RFC 3161 timestamp authority (DigiCert) and to OpenTimestamps. Earlier documents carry only the file time of the server.

[timeline.md](timeline.md) gives, for each headline label, when its rule was written and the designated time of its reading. [The chronology](../supplement/chronology.md) lists every earlier access to files and numbers and governs the interpretation; see also [timeline_correction.md](timeline_correction.md).

| Document | Written (file time, US Eastern) | Read-only copy | External timestamp | SHA-256 |
|---|---|---|---|---|
| Verdict criteria and wording (base registration) | 2026-12-10 00:25 | no | none | `67bfe21134e258960857afef3d63c8d66dfedef33a027bd26194a62f31c7d005` |
| Addendum 2: statistics | 2026-12-10 18:08 | no | none | `794b7e06038a76a61e05ad04b1e698f74486a28eeb8e1aacb52931123f46b573` |
| Addendum 2, erratum | 2026-12-10 18:34 | no | none | `3a4ced7d554472b9cee8d1efcd94dd680d7798fef6a46dde889ff683420f04ea` |
| Addendum 1a | 2026-12-10 20:22 | yes | none | `a1cad670a8641b197862d4c8fda88f257f50d5faef6cea8c17f4f265bec1b8e1` |
| Addendum 1a, erratum 1 | 2026-12-10 20:22 | yes | none | `325be3107953ccdd98eefb6d6163174530ef8054c22de31c62ad11523eaafc9c` |
| Addendum 1b | 2026-12-10 20:22 | yes | none | `1e75e906837f1c07837ac8b14dd79f93065ef7029ccd4ae906cd3be7d85c9af2` |
| Addendum 1c | 2026-12-11 00:53 | yes | none | `ddf06444e3afaca64e1f1de8a8bf03441d0e4065890bed190991a4ab853084c8` |
| Addendum 1d | 2026-12-11 01:00 | yes | none | `d87b4c6525f7819e36e9904cd49a5e981cdd0014732c1a2ef3d73f705886ad31` |
| Addendum 1e part 1 (runs J2, J3) | 2026-12-12 17:09 | yes | none | `60e79651455910b9ff868dbe36442939c52150ad03cacb77ea91058d76321411` |
| Addendum 1e part 2 (reading rules, placement 9.8) | 2026-12-13 09:29 | yes | yes | `215d819b5c7b069ec758bdd9090839aef3992acae5a81718b9143cebd87fc19b` |
| Addendum 1f part 1 (G1X) | 2026-12-12 15:58 | yes | none | `b25f7a3f20e8569bc4226a0e356a623d0fba96cffa44f4fc9de2516f9daf7124` |
| Addendum 1f part 2 (IR anchors, reruns) | 2026-12-12 17:10 | yes | none | `77e0ea1e273a320b6fb7f4610fa692abaecc9de3a24d455adbb8623fac3ea852` |
| Addendum 1f part 3 (deterministic reruns) | 2026-12-13 09:29 | yes | yes | `59e0ae5aac150812bd6ce753bf3b27f5371afb2d91692278a45cbf734998a073` |
| Addendum 1f part 4 (conference-version published values) | 2026-12-13 09:29 | yes | yes | `304c29e31abe7a03d58e2b01db7597a022b40f5356cdf140db2826102c74793c` |
| Addendum 1f part 5 (retune of the fixed arm) | 2026-12-13 07:41 | yes | yes | `730fc3a3cc683fc8eb98e91e26847822e407bd577938d7ce0a24aef103641a55` |
| Addendum 1f part 6 (pre-read completion; disclosures D-1 to D-6) | 2026-12-13 12:28 | yes | yes | `a361082446db3a3eec699c3d2befaf17db8bb78f7e6cd1188c916cf4f5d16a73` |
| Addendum 1f part 7 (IR erratum reread, rerun corrections) | 2026-12-13 14:56 | yes | yes | `fe059c96b112eff5e4d33fefbca9a9518e1ec59bb14f2070619ddff9867cbee9` |
| Addendum 1f part 8 (SAKT rescoring erratum) | 2026-12-13 15:19 | yes | yes | `e9b121bec7ee6969e186279521df8b81e09e05373560ca30c6f4e7528832a807` |
| G5 erratum (table D reading) | 2026-12-13 09:29 | yes | yes | `32d04e221ebe92772d1cfc23b0d4460f21e154f926229dfde2bad505d93e7cc1` |
| G5 erratum, fourth revision | 2026-12-13 11:19 | yes | yes | `3160dc67526456922f53f7a5679279425dd3717a5730f598987cc9d1ff7ec504` |
| Written decision on the inputs of the abstract-count generator | 2026-12-13 18:41 | - | yes | `830ad2e44738a441413d4054a1e0f28b3b38cf7cd6faa3ee7f91bc92f1a96f10` |

The four documents stamped on 13 December at 09:29 were written with CRLF line endings. LF copies were made the same day and their hashes stamped as well.

## Timestamp receipts

The stamped manifests and the receipts that cover them (DigiCert `.tsq` and `.tsr`, OpenTimestamps `.ots`) are not included. Their SHA-256 values are:

| Receipt | Kind | SHA-256 |
|---|---|---|
| R01 | tsq | `14148666a31595a1e17669fb643bfa614d2022d47f7550886564affbffa123ef` |
| R02 | tsr | `baaa8106717b4df0558cd5ac0d3f93f9efe0ecdcf3e5b94e85536c45fa0f0374` |
| R03 | manifest | `5e5234152bdeb4a92bb3a5ae199e51923e164a46c00122f252407145f8804ac6` |
| R04 | tsq | `e6a8e341a0144d7fb633d5280810fcd0c8e66030c28d6c03af040ea87b046459` |
| R05 | tsr | `49da938ed59c6fa14462a72f91b93dbc4374d470c1ff799abc0cb5195564a822` |
| R06 | manifest | `2b4dc8e0f7da3e1a1dd67ff5eba74582a7c720b8160391e4e901d554bf4b9aab` |
| R07 | ots | `a8e9528aadf63c4e6124d5ee66f7ce3db2b9e233fef6ef10f46a72eb35e8aec3` |
| R08 | tsq | `b777e3fe5f323d81edebb0e2c7f1fe057993d6cf2cd1c50158d7c1117d3beb7c` |
| R09 | tsr | `07b487ed3e21a82236c9eb385d094e6fc5b721cbc7b7789bf7cdbfad329e0cf6` |
| R10 | tsq | `f8b866b2f31c380e5eabe04fe714675472c7954c7167648251b0b0f072569f0c` |
| R11 | tsr | `d90ebeca7572d4899535fb5acb42ce38a5909432fb1e85ff14282e247d512aac` |
| R12 | tsq | `babde0806947d9a9faed873dcdc2c3621c94369a822bc399ec14a3b77c73d8f9` |
| R13 | tsr | `f3c92cb5462d234c7ef1d18a30a346c9962cd868cec447f831cdacd402f0ba20` |
| R14 | tsq | `d2fd3c119aecd1d40a406150a9ec9c16cba2da5738f61aee0b617cecd3df5cb1` |
| R15 | tsr | `66b3c32dfdbade4e5f18ac4e5199ffd8173548826e41699d613f216ffe7a531e` |
| R16 | manifest | `6ce1b278770048889c330c89770a8967077f1d220325a03ab1fb5e530bf135e0` |
| R17 | ots | `53ddd963cde0670621eb36ddaabd43766bdc7612085e45215f98657d866fae65` |
| R18 | manifest | `e5ff111af6df7397bb7a30bbed488e224640b9c272c724000259174441eba945` |
| R19 | ots | `5bd46674fba99614c256ced204ab87ff0bc4882d37133e4b4ed9a9d84b5f5d6a` |
| R20 | manifest | `6d7fb75e9eaadb3de89e7da9c2f175079bb70d93248157c91350d2e9c0148f19` |
| R21 | ots | `1aab7fd58654df88dad7bd86cf5579865e771a56a8b53cf500fa93f8b378b092` |
| R22 | manifest | `e5e9bb80bd585ccf328fcd07e2be961fe8c9d1ab3477d1af5b454535d981b3d6` |
| R23 | ots | `0952aa01dfc7ff13aefb0d7463290f5c61803369192924ebf011fc0f79e49489` |
| R24 | ots | `523ffa55f35d54478a97d8498c5bdb669dc005b53ee757e3e5e64435478b8551` |
| R25 | manifest | `affb921bb59e31111af649142ca6d3edba0377f96dc583f88ae98ae61ded8382` |
| R26 | ots | `e1c9116cb745eda20b2772302fcf6ed4f60ae14ce3bfe4267ba3c2ed535a4310` |
| R27 | ots | `d7d985e34c0316792972f048c18be77d73b1c2cea3eff94b6c6029f6dec1bea0` |
| R28 | tsq | `90d5138db634a9685211f8e22dc640ac39f1c789e19d468cb3f24029c8075564` |
| R29 | tsr | `1cc7bd8379dce393123396d2ca7465b044977f5a0de1fe2b4831fd2fcd9512da` |

A receipt is checked with `openssl ts -verify -in <receipt>.tsr -data <manifest> -CAfile <DigiCert chain>` or `ots verify <manifest>.ots`. Each manifest lists the SHA-256 of the stamped documents, which equal the last column of the first table.

## Access and process disclosures

Addendum 1e part 2 (its appendix A), addendum 1f part 6 (D-1 to D-6) and part 7 disclose program access before registration, details of the reading days and deviations. The chronology covers them in English. Appendix B of the paper lists the rules written after related results had been seen.
