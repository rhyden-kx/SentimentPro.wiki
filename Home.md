# Natural Language Processing for Product Management
## Overview of NLP
Natural Language processing refers to the combination of linguistics, statistics and machine learning models to enable computers to understand  human language and generate text and speech. ([IBM](https://www.ibm.com/topics/natural-language-processing)).

NLP has seen many developments in the last decade ([Khurana et al., 2022](https://doi.org/10.1007/s11042-022-13428-4)), allowing this process to be adopted for a variety of uses, including text summarization, speech recognition, and natural language generation. 

One common usage of NLP and machine learning is for Sentiment Analysis, that is the ability for machines to gauge the feelings of a particular text. The task consists of training machine learning algorithms to understand the relationship of texts after being trained on large amounts of text-based data. 
## Relevance of NLP in product management
There has been an exponential increase in the amount of data being stored, especially with regards to product management. Digitalization of product management has been pushed as a beneficial method of monitoring products to decrease complexities in organising and management ([Grigoryan et al., 2023](https://doi.org/10.1016/j.procir.2023.03.099)).

Such movements have led to customer feedback being digitised, in the form of reviews. Reviews are commonplace in many distribution platforms, as a method for consumers to share their opinions about a particular product. Typically, reviews include both text feedback, as well as a star rating (usually on a scale of 1-5), and are critical in tracking consumer needs and feelings. 

Sentiment Analysis is thus largely beneficial in automating the analysis process of text-based reviews and providing summaries of the reviews as well as sentiment scores. Utilising the NLP methods mentioned earlier such as text summarization, product managers can harness machine learning to generate insight reports about their product given all the reviews, and thus make more data-driven decisions. Not only does this speed up the process, it also directly provides feedback to managers about their product without needing to trawl through large chunks of data.
## Common Preprocessing Steps for NLP
The following are a few common preprocessing steps done to data to prepare them for NLP. There are also code chunks taken from ([De Silva, 2023](https://medium.com/@maleeshadesilva21/preprocessing-steps-for-natural-language-processing-nlp-a-beginners-guide-d6d9bf7689c9)) that can be applied to your own data for you to try out preprocessing. You can refer to ([De Silva, 2023](https://medium.com/@maleeshadesilva21/preprocessing-steps-for-natural-language-processing-nlp-a-beginners-guide-d6d9bf7689c9)) for a more detailed explanation and even more preprocessing steps that have been left out here. 
### Text Cleaning
Converting text to lowercase since python is a case sensitive programing language:
```
df = df.applymap(lambda x: x.lower() if isinstance(x, str) else x)
```

Removing non-word and non-whitespace characters:
```
df = df.replace(to_replace=r'[^\w\s]', value='', regex=True)	
```

Removing digits:
```
df = df.replace(to_replace=r'\d', value='', regex=True)
```
### Tokenization
Breaking down large blocks of text (paragraphs or sentences) into smaller units.
<img width="998" alt="Screenshot 2024-04-26 at 1 22 36 AM 2" src="https://github.com/rhyden-kx/SentimentPro/assets/156909793/5f8b6a09-6c6e-4b67-b989-1dfa0befcd36">
```
import nltk
from nltk.tokenize import word_tokenize

df['Message'] = df['Message'].apply(word_tokenize)
```

### Lemmatization
Removes inflection endings and return only the base/dictionary form of a word aka the ‘Lemma’.
<img width="677" alt="Screenshot 2024-04-26 at 1 28 12 AM" src="https://github.com/rhyden-kx/SentimentPro/assets/156909793/6155d71d-84e8-4768-9d52-96ad4acb7771">
```
import nltk
nltk.download('averaged_perceptron_tagger')
import nltk
nltk.download('wordnet')

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
import pandas as pd

# initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# define function to lemmatize tokens
def lemmatize_tokens(tokens):
    # convert POS tag to WordNet format
    def get_wordnet_pos(word):
        tag = nltk.pos_tag([word])[0][1][0].upper()
        tag_dict = {"J": wordnet.ADJ,
                    "N": wordnet.NOUN,
                    "V": wordnet.VERB,
                    "R": wordnet.ADV}
        return tag_dict.get(tag, wordnet.NOUN)
    
    # lemmatize tokens
    lemmas = [lemmatizer.lemmatize(token, get_wordnet_pos(token)) for token in tokens]
    
    # return lemmatized tokens as a list
    return lemmas

# apply lemmatization function to column of dataframe
df['lemmatized_messages'] = df['Message'].apply(lemmatize_tokens)
```

### Stemming
Obtaining the root form of a word by cutting off the ends.
<img width="667" alt="Screenshot 2024-04-26 at 1 29 39 AM" src="https://github.com/rhyden-kx/SentimentPro/assets/156909793/ad3d8bf0-fb50-45fa-9a28-00c32e9db528">

```
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import pandas as pd

# Initialize the Porter Stemmer
stemmer = PorterStemmer()

# Define a function to perform stemming on the 'text' column
def stem_words(words):
    return [stemmer.stem(word) for word in words]

# Define a function to perform stemming on the 'text' column
def stem_words(words):
    return [stemmer.stem(word) for word in words]

# Apply the function to the 'text' column and create a new column 'stemmed_text'
df['stemmed_messages'] = df['Message'].apply(stem_words)
```

## Common NLP Techniques
### Topic Modelling
Overall Latent Semantic Analysis (LSA) focuses on uncovering the underlying relationships between words, while Latent Dirichlet Allocation (LDA) seeks to uncover the underlying topics in a corpus of text. Both are techniques for topic modelling but they rely on different underlying assumptions. 

#### Latent Semantic Analysis (LSA)
Underlying assumption: Words with similar meanings will appear in similar documents.
LSA creates a word-document matrix by creating a word count matrix where rows represent unique words and columns represent documents. Singular Value Decomposition (SVD) to reduce the dimensionality of the term-document matrix and is based on the assumption that words with similar meanings will appear in similar documents. Document similarity is then measured using Cosine similarity, calculating the cosine of the angle between document vectors. A value close to 1 indicates high similarity in terms of word usage while a value near 0 indicates large differences. 

#### Latent Dirichlet Allocation (LDA)
Underlying assumption: Documents consist of words that assist in identifying topics.
LDA functions as a Bayesian network, indicating it operates as a generative statistical model assuming that documents consist of words that assist in identifying topics. Consequently, documents are associated with a collection of topics through the allocation of each word in the document to distinct topics. This approach disregards the sequence of words within a document, treating them as an unordered set of words, a bag of words.

Let's try applying both of these techniques to the same set of data. The following code is taken from [Pykes (2023)](https://www.datacamp.com/tutorial/what-is-topic-modeling) which you can refer for a more detailed explanation. 

Creating a corpus:
```
# Creating example documents
doc_1 = "A whopping 96.5 percent of water on Earth is in our oceans, covering 71 percent of the surface of our planet. And at any given time, about 0.001 percent is floating above us in the atmosphere. If all of that water fell as rain at once, the whole planet would get about 1 inch of rain."

doc_2 = "One-third of your life is spent sleeping. Sleeping 7-9 hours each night should help your body heal itself, activate the immune system, and give your heart a break. Beyond that--sleep experts are still trying to learn more about what happens once we fall asleep."

doc_3 = "A newborn baby is 78 percent water. Adults are 55-60 percent water. Water is involved in just about everything our body does."

doc_4 = "While still in high school, a student went 264.4 hours without sleep, for which he won first place in the 10th Annual Great San Diego Science Fair in 1964."

doc_5 = "We experience water in all three states: solid ice, liquid water, and gas water vapor."

# Create corpus
corpus = [doc_1, doc_2, doc_3, doc_4, doc_5]
```

Preprocessing Steps:
```
# Code source: https://www.analyticsvidhya.com/blog/2016/08/beginners-guide-to-topic-modeling-in-python/

import string
import nltk
nltk.download('stopwords')
nltk.download('wordnet')  
nltk.download('omw-1.4')  
from nltk.corpus import stopwords
from nltk.stem.wordnet import WordNetLemmatizer

# remove stopwords, punctuation, and normalize the corpus
stop = set(stopwords.words('english'))
exclude = set(string.punctuation)
lemma = WordNetLemmatizer()

def clean(doc):
    stop_free = " ".join([i for i in doc.lower().split() if i not in stop])
    punc_free = "".join(ch for ch in stop_free if ch not in exclude)
    normalized = " ".join(lemma.lemmatize(word) for word in punc_free.split())
    return normalized

clean_corpus = [clean(doc).split() for doc in corpus]
```

Importing gensim:
```
from gensim import corpora

# Creating document-term matrix 
dictionary = corpora.Dictionary(clean_corpus)
doc_term_matrix = [dictionary.doc2bow(doc) for doc in clean_corpus]
```

LSA 
```
from gensim.models import LsiModel

# LSA model
lsa = LsiModel(doc_term_matrix, num_topics=3, id2word = dictionary)

# LSA model
print(lsa.print_topics(num_topics=3, num_words=3))

"""
[
(0, '0.555*"water" + 0.489*"percent" + 0.239*"planet"'), 
(1, '0.361*"sleeping" + 0.215*"hour" + 0.215*"still"'), 
(2, '-0.562*"water" + 0.231*"rain" + 0.231*"planet"')
]
"""
```

LDA:
```
from gensim.models import LdaModel

# LDA model
lda = LdaModel(doc_term_matrix, num_topics=3, id2word = dictionary)

# Results
print(lda.print_topics(num_topics=3, num_words=3))

"""
[
(0, '0.071*"water" + 0.025*"state" + 0.025*"three"'), 
(1, '0.030*"still" + 0.028*"hour" + 0.026*"sleeping"'), 
(2, '0.073*"percent" + 0.069*"water" + 0.031*"rain"')
]
"""
```




### Sentiment classification
#### Supervised models
Supervised models are trained on very large corpora of labelled data. An example of a supervised model for NLP is logistic regression. Given a large dataset of reviews with a binary labelled sentiment, a train test split is first done. The train and test text data are then transformed into numerical features. The logistic regression model is then trained using the training data and the corresponding target sentiment. The model would learn the relationship between the transformed features and the target sentiments. After training, the model can predict on unseen text data. Accuracy can be measured by fitting the model with the transformed test text data to predict the sentiment and comparing the result with the true sentiment from the test data. Other supervised models include Naive Bayes classification and Random Forest classification.

#### Unsupervised models
Unsupervised Models do not require labelled data, but rather, they learn on their own to extract crucial patterns of the text data. For example, SentiWordNet and VADER are rule-based unsupervised models ([Kim, 2023](https://srish6.medium.com/sentiment-analysis-using-the-sentiwordnet-lexicon-1a3d8d856a10)). Given unlabelled text, these models are able to determine and classify the sentiment according to the lexical dictionaries and underlying text structure and patterns. Unsupervised methods are useful as labelled data are scarce.
 

### General case studies (brief) of how NLP used in real-world application in product management
NLP allows product managers to make use of user-generated text data such as reviews, feedback, comments, and support inquiries. They can then use this data to  identify suitable improvements to their product or features. NLP also enables the processing and analysis of unstructured text data, rendering it a valuable asset for tasks such as market research, competitive analysis, and trend monitoring.

### Topic Modelling & it’s relation to product management
Customer service departments can employ topic modelling to categorise and prioritise customer support tickets. By clustering tickets into topics such as "billing issues," "technical support," or "product feedback," support teams can efficiently allocate resources and respond to customer inquiries more effectively. This can help in creating more efficient self-service options or directing customer inquiries to the most appropriate responders. Additionally, in product management, topic modelling might be used to understand customer opinions and experiences by analysing product reviews and feedback, allowing companies to pinpoint areas for improvement or enhancement.

Moreover, companies in content creation and marketing might apply topic modelling to curate and generate content that better aligns with user interests or current trends. This can include automated tagging of content or routing information to relevant departments, like directing billing-related inquiries to the accounting team.

Companies can also use topic modelling to analyse large volumes of textual data, such as social media conversations, reviews, and forum discussions, to identify emerging trends and consumer preferences. By extracting latent topics from unstructured text, analysts can gain valuable insights into market dynamics and consumer behaviour.

### NPS Scoring & it’s relation to product management
Companies utilise NLP techniques to analyse the textual comments provided by customers in NPS surveys. Apple, Airbnb and Amazon are all companies that are known to use NPS scoring as they rely heavily on customer satisfaction to maintain their reputation and growth. Product managers can extract valuable insights from sentiment analysis of NPS feedback to understand customer perceptions of specific product features, identify pain points, and prioritise product improvements accordingly. 

NLP-powered systems integrate NPS feedback with other sources of customer feedback, such as social media mentions, reviews, and support tickets. By aggregating and consolidating diverse sources of customer feedback, product managers gain a holistic view of customer sentiment and preferences. This integrated approach allows for more comprehensive analysis and enables product managers to make informed decisions about product strategy and development.

## Case Study: SentimentPro (Our Product)

<img width="354" alt="Screenshot 2024-04-26 at 6 57 15 PM" src="https://github.com/rhyden-kx/SentimentPro/assets/156909793/e6fe76f7-4eee-4a60-9d98-d4b00ae4f00b">

### Link to SentimentPro Repository & Technical report
*[SentimentPro Github](https://github.com/rhyden-kx/SentimentPro/tree/main)
*[SentimentPro Technical Report](https://docs.google.com/document/d/18U_5O1MlJ_fYsuw4uG6OP9G5r6AiaGz79PiHJDDFejc/edit?usp=sharing)
### Project Objectives
* Objective 1: To evaluate customers’ sentiments towards GXS’ services and products for future development.
* Objective 2: Comparing GXS service and product quality with other companies in the market. 
* Objective 3: Assist end users in making data-driven decisions by providing actionable insights for specific users through the use of interactive visual elements like trend analysis charts. 
### Milestone plan/timeline + Task allocation
![Workflow table](https://github.com/rhyden-kx/SentimentPro/blob/main/Wiki/Screenshot%202024-04-26%20170759.png)
### Data Gathering
### Pre-Processing of Data

For the purpose of LDA modelling, creating the dictionary and corpus is essential after cleaning the data (tokenisation etc):

1. Dictionary Creation: The first step is to create a dictionary that maps each unique word in the cleaned data to a unique numerical identifier. Gensim's corpora. A dictionary class can be utilised for this task.

2. Once the dictionary is created, the next step is to generate the corpus. The corpus is a collection of documents represented in bag-of-words format, where each document is represented as a list of tuples containing word IDs and their corresponding frequencies. This can be achieved using the doc2bow() function provided by Gensim.

By creating the dictionary and corpus, we transform the cleaned textual data into a format suitable for LDA modelling, enabling the extraction of meaningful topics from the corpus.

### Training & Running models
### LDA
Our topic modelling model employed Latent Dirichlet Allocation (LDA) using the Mallet implementation, leveraging Gensim's wrapper package for efficient processing. After preprocessing the App Store review corpus, the model identified ten distinct topics. Each topic was labelled based on the dominant themes extracted, including 'App Responsiveness,' 'Money Growth (Interest Rates),' 'Customer Services,' and others. This analysis provided valuable insights into prevalent sentiments and themes expressed by users, empowering strategic decision-making for app developers and stakeholders within GXS Bank. The model's output serves as a foundation for understanding customer feedback trends, guiding product improvements, and enhancing overall user experience.

### Vader
The model we employed for sentiment analysis of the reviews is VADER (Valence Aware Dictionary and sEntiment Reasoner), a lexicon and rule-based sentiment analysis model. VADER has a dictionary of tokens with a tagged score based on its polarity and intensity. As a rule-based model, it also accounts for grammatical and syntactical rules and can capture degree modifiers that can impact the overall sentiment. 
By passing our processed reviews that have already been split into topics and subtopics, VADER returns a positive, negative, neutral and compound score.
The positive, negative and neutral scores add up to 1 as they represent the ratio of the text that falls into that sentiment category. The compound score runs from -1 to 1 where -1 represents most negative sentiment and +1 represents most positive sentiment. 
In order to obtain a Net Promoter Score(NPS) that runs from 0 to 10, we focused on the compound score and mapped it to the corresponding NPS by dividing the compound score into intervals of 2/11. With the mapped NPS, we then classified the reviews as either Promoters, Detractors or Passives. NPS of 0-6 are Detractors, 7-8 are Passives and 9-10 are Promoters.
Overall NPS by topic or subtopic is  ((Promoter count-Detractor count) / Total count) x 100. With this score that ranges from -100 to +100, it provides an overview of the general sentiment on GXS Bank.

###
We utilised h2oGPTe for part of the project, specifically its extract_data function. 
h2oGPTe, an open-source expert question-answering AI system developed by H2O.ai, and offers many functions such as sentiment analysis, data extraction, and summarisation.
h2oGPTe facilitates our project by helping us summarise a chunk of reviews and output potential improvements that could be made to the application. Similarly, h2oGPTe is capable of identifying subtopics within the given list of reviews.

## Visualising Results and Insights 
### Dashboard
The dashboard is divided into several sections for easy navigation and understanding. At the side below the SentimentPro logo is the navigation bar, which contains links to different pages of the dashboard, such as NPS, Trends, Review Rater and Credits. By clicking on the different tabs, you will be brought to the respective pages.

### Graphs
After reaching the dashboard page, you may interact with the various data visualization available.
You may zoom in by dragging a portion of the plotly graphs. 
Refer to ([plotly](https://plotly.com/chart-studio-help/zoom-pan-hover-controls/)) for more information.

### NPS analysis Graph

The default Net Promoter Score Analysis bar graph shows NPS for the top 10 topics identified through Topic Modeling over the date range of the entire dataset. 
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/nps%20bar%20graph%20annotated.jpg)
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/reviews%20table%20annotated.jpg)
1. Click on the date range bar to choose your date range of interest.
2. Select the bar of the topic you are interested in for a graph that further breaks down into NPS for subtopics below. 
3. Click on the tabs above for breakdown of topics based on their respective NPS categories – Promoter, Detractor and Passive. 
4. Select a topic from the dropdown to view individual reviews for that topic.

### Trends in Review

The default Trends in Review time series graph displays the trends of the top 10 topics over the date range of the entire dataset. 
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/trends%20in%20review%20annotated.jpg)
There are also the insights per subtopic generated by generative AI. 
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/insights%20table%20annotated.jpg)
1. Click on the dates bar to filter your date range of interest
2. Select topic from dropdown bar to display the trends of subtopics.
3. Key in keywords in the search field for relevant issues and insights of interest. 

### Review rater

Review rater has two input options. 
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/review%20rater%20annotated.jpg)
* Upload a csv file
* Type in review in textbox

1. Insert your review data
2. Click the analyze button to generate real time ratings of the reviews. 

## Testing & Evaluation
### Accuracy of models

1. In NLP, assessing the accuracy of topic modelling algorithms like Latent Dirichlet Allocation (LDA) is crucial for ensuring the quality of generated topics. One common method for evaluating LDA models is by calculating coherence scores. Coherence scores measure the degree of semantic coherence among the top words within each topic. A higher coherence score indicates that the words in a topic are more semantically related and thus, the topic is more interpretable. By leveraging coherence scores, NLP practitioners can quantitatively assess the performance of their LDA models and refine parameters for optimal topic extraction. This evaluation metric is particularly valuable for understanding the thematic coherence and interpretability of topics extracted from large textual datasets, aiding in tasks such as sentiment analysis

2. To assess accuracy of our sentiment analysis, we compared the output of VADER with the original customer ratings. Every review has a star rating by the user that can range from 1 to 5. We took these ratings as the baseline to test the accuracy. The star ratings are mapped where 1-3 as Detractor, 4 as Passive and 5 as Promoter as we try to align it with the original NPS scale.  We defined accuracy to be the percentage of reviews whose star ratings match the sentiment produced using NPS. Based on this method, the accuracy we got was 64.1%.

3. While subjective, human evaluation was used to assess the accuracy and quality of h2oGPTe output. From our observation, the h2oGPTe model exhibits a relatively high accuracy in summarising the reviews. However, there may be cases of hallucinations when there are too few reviews for it to analyse. As for subtopic identification, h2oGPTe seemed to be capable of accurately identifying the suitable subtopic each review falls under. There will be cases where it is unable to classify the reviews and hence categorises them as ‘Others’ instead.


### User feedback for interface

Our dashboard underwent 3 rounds of evaluations and revisions. For each round, we tested our actual dashboard with different groups of users. 

Using the first version, a consultation was held with Professor Sergio to determine the best type of visualisations to display our data based on the business objective. Changes were made to develop a second version. 

The second version was tested with 5 random students via blind and contextual testing. For blind testing, participants were tasked to use the dashboard without prior knowledge of the context of SentimentPro in order to assess the dashboard's intuitiveness and usability. For contextual testing, participants were given a demonstration and explanation of the different features of the dashboard. After these 2 tests, they were made to answer a series of questions regarding the UI/UX of the dashboard and how effective the visualisations were. Based on our observations and the feedback received, we came up with the final version. 

The final product had minor refinement from our intended mockup. The product was assessed by a business representative to validate the success of the dashboard in meeting the company’s business objectives.

## Best Practices 

### Seeded LDA
You can also exploring seeding your LDA model, to turn fully-unsupervised training method into a semi-supervised training method. To do so topics are predefined with a few "seed" words. You may refer to an article by [Vanguarde (2022)](https://www.kaggle.com/code/vanguarde/guided-lda-light-eda-semi-supervised-tm#Table-of-Content) for a detailed tutorial with code examples.

### Displaying Data: Purposeful visualizations
You should understand the business objectives and the purpose of wanting to display the particular data. Use the chart ([Avery, 2023](https://www.notitia.com.au/post/data-visualisation-how-to-select-the-right-graph-chart-or-table)) below to aid in your decision making process:
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/visualisation%20chart.png)

When displaying displays, be aware of certain fallacies that can lead to misrepresentation of data:
1. Correlation vs. Causation: Just because two things are related (correlated) doesn't mean that one causes the other. For example, ice cream sales and drowning deaths are correlated because both happen more in summer, but eating ice cream doesn't cause drowning.
2. Simpson's Paradox: This occurs when a trend appears in different groups of data but disappears or reverses when these groups are combined. It's important to look at data both as a whole and break it down into smaller parts to avoid misinterpretation.
3. Data Dredging (or Cherry-Picking): This occurs when someone looks at many different variables until they find one that shows a significant result, without pre-specifying which variable they would analyze. It's important to define your intended outcome before analyzing data to avoid this bias.
4. False Correlation: This is when two variables appear to be related, but there's no real connection between them. For example, there might be a correlation between the number of storks and the number of babies born in a country, but storks don't deliver babies.

Lastly, visualisations should enhance user experience through practices of designing an effective user interface:
1. Clarity and Simplicity: Clear and simple visualizations help users quickly grasp the information without confusion. Avoid clutter and unnecessary complexity.
2. Consistency: Consistent design elements such as colors, fonts, and layouts across the dashboard create a cohesive and familiar experience for users, making it easier for them to navigate and understand the data.
3. User-Centered Design: Design the dashboard based on the needs and preferences of the users. Understand their goals and tasks to create a dashboard that meets their requirements effectively.
4. Interactive Elements: Incorporate interactive elements such as filters, drill-down options, and tooltips to allow users to explore the data and gain deeper insights based on their interests.
5. Testing and Iteration: Regularly test the dashboard with users to identify usability issues and gather feedback for improvement. Iterate on the design based on user feedback to enhance the overall UI/UX.

### Choosing interface software
Check with your client for their preferred data visualization tools. Some commonly used interface today includes Tableau and Power BI.
![](https://github.com/rhyden-kx/SentimentPro/blob/main/data/screenshots/dashboards%20tools.png)

Each of these dashboard tools has different pros and cons to consider, based on prices, database support capabilities, data visualization capabilities, ease of use and requirement of coding knowledge.

If sensitive and private data is of concern, you can consider building a custom dashboard with authentication and encryption implemented.

### Other libraries they can try (LDA, sentiment, GenAi)
LDA
- gensim
- scikit-learn
- Mallet
- PyMC3
- lda2vec

Sentiment Analysis
- NLTK
- TextBlob
- Bert
- Flair
- PyTorch

GenAI
- Bert
- T5
- OpenAI
- BigGAN
- h2oGPTe


## References
Avery, A. (2023, September 21). Notitia blog: Data Visualisation: How to select the right graph. Notitia Blog | Data Visualisation: How to select the right graph. https://www.notitia.com.au/post/data-visualisation-how-to-select-the-right-graph-chart-or-table 


De Silva, M. (2023, August 29). Preprocessing steps for Natural Language Processing (NLP): A beginner’s guide. Medium. https://medium.com/@maleeshadesilva21/preprocessing-steps-for-natural-language-processing-nlp-a-beginners-guide-d6d9bf7689c9 

Grigoryan, K., Fichtler, T., Schreiner, N., Rabe, M., Panzner, M., Kühn, A., Dumitrescu, R., & Koldewey, C. (2023). Data-driven product management: A Practitioner-Driven Research Agenda. Procedia CIRP, 119, 290–295. https://doi.org/10.1016/j.procir.2023.03.099 

Khurana, D., Koli, A., Khatter, K., & Singh, S. (2022). Natural language processing: State of the art, current trends and challenges. Multimedia Tools and Applications, 82(3), 3713–3744. https://doi.org/10.1007/s11042-022-13428-4 

IBM. (n.d.). What is natural language processing? IBM - United States. https://www.ibm.com/topics/natural-language-processing

Kim, C. (2023, January 5). Unsupervised sentiment analyis with sentiwordnet and vader in python. Medium. https://medium.com/@chyun55555/unsupervised-sentiment-analyis-with-sentiwordnet-and-vader-in-python-a519660198be

Pykes, K. (2023, October 19). What is Topic Modeling? An Introduction With Examples. Datacamp. https://www.datacamp.com/tutorial/what-is-topic-modeling

Vanguarde. (2022, February 14). Guided LDA. Light EDA + Semi-supervised TM. Kaggle. https://www.kaggle.com/code/vanguarde/guided-lda-light-eda-semi-supervised-tm#4.-Modeling