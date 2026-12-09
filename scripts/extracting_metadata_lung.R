library(Seurat)
library(Matrix)
library(data.table)
library(ggplot2)
library(dplyr)

setwd("/Volumes/HD_rafael/DPhil/xenium_lung/inputs")

# from GEO accession GSE250346
xenium_data <- readRDS("GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds")

write.table(rownames(xenium_data), "all_gene_names.tsv", 
            row.names = FALSE, col.names = FALSE, quote = FALSE)

metadata <- xenium_data@meta.data

table(metadata$final_CT)

write.csv(metadata, "/Users/macbookpro/Desktop/DPhil_Oxford/GRAND_PROJECT/frameworks_developed/molecular_consensus/metadata/metadata_lung.csv")
