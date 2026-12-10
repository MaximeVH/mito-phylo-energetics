# Export the filtered COMADRE matrices to JSON
#
# Filters: unmanipulated, U/F split, fecundity measured, not captive, no
# survival > 1, known projection interval. Base R only.
# Run from the repository root: Rscript scripts/01_data/export_comadre.R
# Output: data/inputs/comadre/comadre_filtered.json

library(jsonlite)
e <- new.env()
load(file.path("data", "inputs", "comadre", "COMADRE_v.4.26.4.0.RData"), envir = e)
cd <- e$comadre
m <- cd$metadata
num <- function(x) suppressWarnings(as.numeric(as.character(x)))
pi_ <- num(m$ProjectionInterval)
ok <- which(m$MatrixTreatment == "Unmanipulated" & m$MatrixSplit == "Divided" &
            m$MatrixFec == "Yes" & (is.na(m$MatrixCaptivity) | m$MatrixCaptivity == "W") &
            !is.na(m$SurvivalIssue) & m$SurvivalIssue <= 1 & !is.na(pi_) & pi_ > 0)
out <- lapply(ok, function(i) {
  cls <- cd$matrixClass[[i]]
  list(MatrixID = m$MatrixID[i], species = m$SpeciesAccepted[i], phylum = m$Phylum[i],
       class = m$Class[i], order = m$Order[i], family = m$Family[i],
       interval = pi_[i], composite = m$MatrixComposite[i],
       U = unname(cd$mat[[i]]$matU), F = unname(cd$mat[[i]]$matF),
       stage_class = as.character(cls$MatrixClassOrganized))
})
write_json(out, file.path("data", "inputs", "comadre", "comadre_filtered.json"),
           digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
cat("exported", length(out), "matrices of", length(unique(m$SpeciesAccepted[ok])), "species\n")
