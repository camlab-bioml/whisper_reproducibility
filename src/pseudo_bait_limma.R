# limma pseudo-bait calls (Supplementary Fig. 15).
# Usage: Rscript src/pseudo_bait_limma.R <intensity.tsv> <limma.tsv> <output folder>

suppressPackageStartupMessages(library(limma))

args <- commandArgs(trailingOnly = TRUE)
INTENSITY_FILE <- args[1]
PUBLISHED <- args[2]
OUT_DIR <- args[3]
POOL <- c('Empty_1', 'Empty_2', 'Empty_3',
          'NminiTurbo_1', 'NminiTurbo_2', 'NminiTurbo_3')
FIXED <- c('EGFP_1', 'EGFP_2', 'EGFP_3')
Q_GRID <- round(seq(0.005, 0.2, by = 0.005), 3)
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

data <- read.csv(INTENSITY_FILE, sep = '\t', header = TRUE)
data <- data[!duplicated(data$Protein) & !duplicated(data$Protein, fromLast = TRUE), ]
data <- data[data$Protein != '' & !is.na(data$Protein), ]
logd <- log2(data[-c(1)] + 1)
rownames(logd) <- data$Protein
samples <- colnames(logd)
group <- as.factor(ifelse(grepl('ACTB', samples), 'ACTB',
                   ifelse(grepl('CTNNA1', samples), 'CTNNA1',
                   ifelse(grepl('KRT8', samples), 'KRT8',
                   ifelse(grepl('LMNA', samples), 'LMNA',
                   ifelse(grepl('MAPRE3', samples), 'MAPRE3', 'Control'))))))
design <- model.matrix(~0 + group)
colnames(design) <- levels(group)
cm <- makeContrasts(ACTB = ACTB - Control, CTNNA1 = CTNNA1 - Control,
                    KRT8 = KRT8 - Control, LMNA = LMNA - Control,
                    MAPRE3 = MAPRE3 - Control, levels = design)
fit <- eBayes(contrasts.fit(lmFit(logd, design), cm))

main <- do.call(rbind, lapply(colnames(cm), function(b) {
  t <- topTable(fit, coef = b, number = Inf, sort.by = 'none')
  data.frame(Bait = b, Protein = rownames(t), logFC = t$logFC,
             P.Value = t$P.Value, t = t$t)
}))
main <- main[main$Protein != 'birA', ]

pub <- read.delim(PUBLISHED)
chk <- merge(main, pub[, c('Bait', 'Protein', 'P.Value')],
             by = c('Bait', 'Protein'), suffixes = c('', '_pub'))
stopifnot(nrow(chk) == nrow(pub), max(abs(chk$P.Value - chk$P.Value_pub)) < 1e-8)

main$p1 <- ifelse(main$t > 0, main$P.Value / 2, 1 - main$P.Value / 2)
main$adj <- ave(main$p1, main$Bait, FUN = function(p) p.adjust(p, method = 'BH'))
chk <- merge(main, pub[, c('Bait', 'Protein', 'adj.P.Val.one_sided')],
             by = c('Bait', 'Protein'))
stopifnot(max(abs(chk$adj - chk$adj.P.Val.one_sided)) < 1e-8)
baits <- unique(main$Bait)
cutoff <- sapply(Q_GRID, function(q) sapply(baits, function(b) {
  p <- main$p1[main$Bait == b & main$adj <= q]
  if (length(p)) max(p) else -Inf
}))
real_calls <- sapply(Q_GRID, function(q) sum(main$adj <= q))

keep <- rownames(logd) != 'birA'
s_post <- sqrt(fit$s2.post)[keep]
df_tot <- fit$df.total[keep]
unscaled <- sqrt(1 / 3 + 1 / 6)

splits <- combn(POOL, 3, simplify = FALSE)
rows <- list()
for (i in seq_along(splits)) {
  pseudo <- splits[[i]]
  ctrl <- c(FIXED, setdiff(POOL, pseudo))
  lfc <- (rowMeans(logd[, pseudo]) - rowMeans(logd[, ctrl]))[keep]
  p <- pt(-lfc / (s_post * unscaled), df = df_tot)
  rows[[i]] <- data.frame(split = i - 1,
                          pseudo_runs = paste(pseudo, collapse = '+'),
                          nominal_q = Q_GRID,
                          real_calls = real_calls,
                          pseudo_calls = apply(cutoff, 2, function(c)
                            mean(sapply(c, function(x) sum(p <= x)))))
}
write.csv(do.call(rbind, rows), file.path(OUT_DIR, 'limma_calls_by_split.csv'),
          row.names = FALSE)
