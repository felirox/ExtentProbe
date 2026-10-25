# Reproduce the paper's numbers, summaries and figures from the files in this repository.
# Targets that read the dataset images need MEDCLIPSEG_DATA (see README).

PY ?= python
TECTONIC ?= tectonic
export TECTONIC
P := $(PY) paper/scripts
M := $(PY) -m extentprobe

.PHONY: help numbers check reproduce reproduce-data audits audits-data audit-reclmis sensitivity sensitivity-data captions figures docs-assets

help:
	@sed -n '/^## /s/## //p' $(MAKEFILE_LIST)

## numbers          every number in the paper (paper/numbers.tex) from the shipped tables; no datasets
numbers:
	$(P)/paper_numbers.py

## check            numbers, then confirm paper/numbers.tex is unchanged from the committed copy
check: numbers
	@git diff --quiet -- paper/numbers.tex && echo "paper/numbers.tex is identical to the committed copy" \
	  || (git --no-pager diff --stat -- paper/numbers.tex; exit 1)

## reproduce        audits, sensitivity analyses and numbers, from the score tables only
reproduce: audits sensitivity numbers

## reproduce-data   reproduce, plus every step that reads the dataset images
reproduce-data: audits audits-data sensitivity sensitivity-data numbers

## audits           the summaries in data/scores that need only the score tables
audits:
	$(M).retrain_audit_kvasir
	$(M).retrain_audit_busi_qata --dataset Covid19
	$(M).extentseg_audit --tag xs2f_s1
	$(M).extentseg_audit --control
	$(M).leakage_protocol --models "MedCLIPSeg " RecLMIS
	$(M).caption_style_audit
	$(M).sufficiency_table
	$(M).area_stratified
	$(M).robustness_checks a1 a1q a2 a3 a4 a5 a6 amend

## audits-data      the summaries that also read images, masks or caption spreadsheets
audits-data:
	$(M).retrain_audit_busi_qata --dataset BUSI
	$(M).caption_leak_score
	$(M).retrain_caption_leak
	$(M).seq_clusters_merge
	$(M).qata_zone_derivability

## audit-reclmis    the RecLMIS summary; needs OpenAI CLIP's tokenizer (requirements-gpu.txt)
audit-reclmis:
	$(M).reclmis_audit

## sensitivity      sensitivity analyses that need only the score tables
sensitivity:
	$(P)/sens_cluster.py
	$(P)/sens_tables.py
	$(P)/sens_sametext.py

## sensitivity-data duplicate scans, image counts and sizes, and the caption provenance check
sensitivity-data:
	$(P)/sens_dedup.py
	$(P)/sens_misc.py
	$(P)/counts.py
	$(P)/check_poudel_identity.py

## captions         regenerate the caption sets in data/captions and the training sets
captions:
	$(PY) -c "from extentprobe import conditions as c; [c.write_jsonl(c.build(t, seed=0)) for t in ['Kvasir','ClinicDB','CVC300','BKAI','ColonDB','BUSI','Covid19','BUSIVal']]"
	$(M).conditions_only --datasets Kvasir ClinicDB CVC300 BKAI ColonDB BUSI
	$(M).conditions_size
	$(M).conditions_scale
	$(M).conditions_paraphrase --datasets Kvasir ClinicDB CVC300 BKAI ColonDB BUSI Covid19
	$(M).conditions_covid
	$(M).conditions_lobeonly
	$(M).conditions_finegrained --source Kvasir
	$(M).conditions_finegrained --source Kvasir --bins 3
	$(M).honest_v2_captions
	$(M).honest_v2_captions --from b
	$(M).robustness_captions
	$(M).counterfactual_train_captions --dataset Kvasir
	$(M).retrain_captions
	$(M).retrain_captions --busival

## figures          the paper's figures in paper/figs (reads dataset images)
figures:
	mkdir -p paper/figs
	$(P)/plots_v2.py teaser protocol decomposition attributes steering axis retraining leak ladder
	$(P)/fig2_v3.py
	$(P)/fig4_tikz.py
	$(P)/fig4_thumbs.py
	$(TECTONIC) -X compile paper/figs/fig_extentseg_standalone.tex
	cp paper/figs/fig_extentseg_standalone.pdf paper/figs/fig_extentseg.pdf
	$(P)/graphical_abstract.py
	$(P)/cvd_check.py

## docs-assets      rebuild figures, then refresh the README and gallery images
docs-assets: figures
	$(PY) scripts/update_paper_assets.py
