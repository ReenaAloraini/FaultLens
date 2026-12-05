# AI Usage Disclosure 

The code in this project was generated with AI assistance, as described below. 

##  AI tools used
**Tool:** Claude (model Claude Opus 5.5, by Anthropic), in the Claude app, with code running in a cloud Linux sandbox.

ChatGPT 6 was used for writing the prompts given to claude as I had many specifications and ideas, and it provided long prompts so I will provide a summary of the prompts. 
  

| Prompt summary| 	Assistance | Verification and corrections |
|---|---|---|
| (I uploaded the model_development notebook and dataset) Inspect the provided notebook and identify potential methodological and implementation improvements.| Reviewed the existing data processing, training, and evaluation workflow and suggested improvements such as permutation, decision threshold with F2 to improve the results, creating  percentile-based reference ranges using healthy machines from training data.|I applied the improvements I thought were good and I can understand, and it suggested random oversampling but when I tried it the results didn't improve much so I removed it. Also it provided a complicated code in a lot of parts, so I removed it and wrote a simpler code for the things I wanted. |
|Explain the difference between Random Forest's feature importance (which is what I used first) and permutation importance. |Explained both approaches, their interpretation, and their  limitations. |I reviewed the differences and found that permutation was more suitable for model interpretability, and it was very intresting to me so I applied it. |
|Review the model evaluation results and suggest improvements to the visualization methods I used |Suggested clearer presentation of classification metrics, confusion matrices, and performance curves.  | It provided a lot of graphs, I only kept the ones that are useful and I can explain. | 
|Develop a complete Streamlit application using the provided model development notebook and specified functional requirement I provided, and generate the supporting Python modules required by the Streamlit application. |Generated the initial Streamlit application and supporting Python files. | The result was absolutly horrible! very complicated and it generated a lot of files that I thought were uneeded! and the interface was very underwhelming. |
|The current application is too basic and resembles a machine learning demonstration, yet the code is too complicated. Redesign it to provide practical value to the target users, it should have the following:equipment health dashboard with an inspection queue, what-if analysis to simulate changes, maintenance report export, and it should be professional navy interface with Plotly charts |Generated a second version incorporating revised functionalities and interface design. |Tested the revised implementation and identified areas requiring further functional and usability improvements, it was still too complicated | 
|Keep only only __init__.py, preprocessing.py and prediction.py in src/ folder, and remove unecessary functions, I should be able to understand the code completly and edit it myself |Minimized the code while keeping the functionalities needed, and provided explanations and assistance with selected implementation details. |Manually inspected the generated source code, removed unnecessary details, modified selected components, and tested the app |
|Explain the purpose of the generated supporting files and how they interact with the application. |Provided explanations of file responsibilities, dependencies, and execution flow |Reviewed the source code to understand the relationship between the different components |
|Add appropriate exception handling and logging into the application |Generated error-handling procedures and logging statements |Reviewed the implementation and tested the application's behavior |
|Generate basic tests for the application's data-processing and prediction functionality |Suggested test cases and generated testing code |Reviewed the tests and manually tested the corresponding application functionalities |
|Generate a csv file containing new machine samples with problems that I can upload into the app for testing |Generated 40 test-split rows with five problems added by an AI-written script |Reviewd the file, and tested it in the app to see how the app and the models deal with unseen data |
|Generate an exportable maintenance inspection summary containing relevant machine information and prediction results |Implemented report-generation and export functionality |Inspected the exported information and removed unnecessary details |
|The current version of the app does not contain the failure type prediction, integrate individual failure-type predictions I have in the notebook into the application |Generated functionality for loading failure-mode models and displaying their predictions, and it explained the need to keep it optional as a lot of failed machines samples do not have a failure mode |Reviewed the prediction outputs and how it looks within the app, and decided to keep it optional |
|Implement downloadable results for processed data and machine failure prediction |Generated csv export functionality using Streamlit download components |Tested the download functionality and inspected the exported files | 
|Display the trained model's evaluation results within the application |Implemented model performance summaries and evaluation visualizations |Compared the displayed information with the results produced during model development |
|Allow users to select an individual machine observation for further investigation |Implemented observation selection and detailed prediction displays |Tested the selection functionality and checked the consistency of the displayed machine information |
|Finalize the application according to the updated specifications, simplify the implementation, and address the remaining issues |Inspected the files and provided the areas that need review |Manually inspected the generated source the areas that need review and made modifications, and tested the final application |

The development process involved many iterative conversations, follow-up questions, requests for explanations, and incremental code modifications. 


## Independent contributions 

The initial data processing and machine learning notebook was developed independently, including dataset inspection, data cleaning, exploratory data analysis, feature selection, preprocessing, model training, and evaluation.
Claude was subsequently used to review the existing notebook and suggest methodological improvements. Selected recommendations were incorporated into the notebook following review.

Generative AI was used more extensively during the application development stage due to limited prior experience with Streamlit. The application's functional requirements, intended users, and expected behavior were defined by the project developer and communicated to Claude. Four versions of the application were generated through an iterative development process in which feedback was provided to address identified limitations and improve functionality and usability.

The generated implementation was manually inspected, unnecessary details were removed, and modifications were made to improve clarity and suitability for the project requirements. The final application was manually tested to verify its functionality and consistency with the intended workflow.
