# this study statistics v3, group kcdedup (p2/p2_stats3.py; AUC x 100 unless noted)

B = 2000, bootstrap seed 2027; mode: full


## EdNet input dedup (R1-KCD-4, described only: removes sibling events, shortens the history and re-pads together)

- akt: KC level with sibling rows removed from the input 62.85; KC level without siblings in scoring (P2-08) 72.10; question level 67.71; 完整（5 折）
- simplekt: KC level with sibling rows removed from the input 68.65; KC level without siblings in scoring (P2-08) 71.01; question level 65.78; 完整（5 折）
- sparsekt: KC level with sibling rows removed from the input 68.83; KC level without siblings in scoring (P2-08) 70.75; question level 65.80; 完整（5 折）
- dtransformer: KC level with sibling rows removed from the input 66.86; KC level without siblings in scoring (P2-08) 71.62; question level 66.56; 完整（5 折）
