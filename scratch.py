from transformers import pipeline
ner_pipeline = pipeline("ner", model="dslim/bert-base-NER")
res = ner_pipeline("The IPCC released its Sixth Assessment Report in March 2023, warning that global temperatures could exceed 1.5 degrees Celsius above pre-industrial levels by 2030. The report emphasized the urgent need for immediate and deep emission reductions across all sectors. Secretary-General Antonio Guterres called the findings a code red for humanity and urged world leaders to accelerate the phase-out of fossil fuels before the next COP summit.")
for r in res: print(r)

