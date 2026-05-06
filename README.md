# Sequence Diversity Analyser (SDA)
SDA is a tool built to analyse and filter output of MPNN in order to lessen the computational cost in high-throughput pipelines by reducing the number of sequences sampled in fold predictions.

## Current Minimal Working Examples
### Logo
The Sequence Logos show the frequence of amino acids throughout the sequences of the input fasta entries of the input file. Currently there's a purely frequence representing logo and a "consensus" logo showing the residues with high and low consensus.
### Violin
Currently it has been tested to make a violion plot of the sequence "similarity distibution" of the MPNN output. Each fasta entry is compared to one another using the BLOSUM62 matrix and distances are calculated by basically inverting the score, since BLOSUM is positive for similar sequences, and a longer "distance" should represent dissimilarity. From all paiwise alignments, the distance map is used for MultiDimensional Scaling (MDS) to 1D and finally plotted in a violin plot-like fashion, and outputted as a png.

## Experimental work
### Batch analysis
Batch analysis was used to make sequence logos and violion plots for an MPNN experiment using a 2003 designed protein (PDB: 1QYS) as input for the three available MPNN models: Protein, Ligand and Soluble, all employed at T = 0.05 and 0.25

### Compare runs
In an effort to also compare the outputs in-between models compare_runs.py was written, comparing all 600 sequences to each other. A 2D plot was employed for better insights in similarities between output of different model training datasets. The result is shown in cross_run_mds.png.