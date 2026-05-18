import contractions
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from core.constants import MAX_TEXT_LENGTH

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    import nltk
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

stemmer = PorterStemmer()


class CustomTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        orig=False,
        urls=True,
        mentions=True,
        non_alpha=True,
        repeated_chars=True,
        extra_whitespace=True,
        stop_words_removal=True,
        stemming_or_lemmatization=1,
        expand_contractions_flag=True
    ):
        self.orig = orig
        self.urls = urls
        self.mentions = mentions
        self.non_alpha = non_alpha
        self.repeated_chars = repeated_chars
        self.extra_whitespace = extra_whitespace
        self.stop_words_removal = stop_words_removal
        self.stemming_or_lemmatization = stemming_or_lemmatization
        self.expand_contractions_flag = expand_contractions_flag

        # Load spaCy model only when lemmatization requested
        self.nlp = None
        if self.stemming_or_lemmatization == 1:
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_md")
            except Exception as e:
                raise ImportError(
                    "spaCy and the model 'en_core_web_md' are required for lemmatization."
                ) from e

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        """
        Accepts:
            pandas Series of text

        Returns:
            pandas Series of cleaned text
        """

        # Ensure input is a Series
        if not isinstance(X, pd.Series):
            raise TypeError("Input X must be a pandas Series")

        text = X.astype(str).copy()

        if self.orig:
            return text

        #replace ’ with ' to avoid issues with contractions
        text = text.str.replace('’', "'")

    
        # Expand contractions
        if self.expand_contractions_flag:
            text = text.apply(contractions.fix)

        # Lowercase
        text = text.str.lower()

        # Remove URLs
        if self.urls:
            text = text.str.replace(
                r'http\S+|www\S+',
                '',
                regex=True
            )

        # Remove mentions
        if self.mentions:
            text = text.str.replace(
                r'@\w+',
                '',
                regex=True
            )

        # Keep alphabetic chars only
        if self.non_alpha:
            text = text.str.replace(
                r'[^a-z\s]',
                '',
                regex=True
            )

        # Reduce repeated chars
        if self.repeated_chars:
            text = text.str.replace(
                r'(.)\1{2,}',
                r'\1\1',
                regex=True
            )

        # Remove extra whitespace
        if self.extra_whitespace:
            text = text.str.replace(
                r'\s+',
                ' ',
                regex=True
            ).str.strip()

        # Remove stopwords
        if self.stop_words_removal:
            text = text.apply(
                lambda x: ' '.join(
                    word for word in x.split()
                    if word not in stop_words
                )
            )

        # Stemming
        if self.stemming_or_lemmatization == 0:
            text = text.apply(
                lambda x: ' '.join(
                    stemmer.stem(word)
                    for word in x.split()
                )
            )

        # Lemmatization
        elif self.stemming_or_lemmatization == 1:
            text = text.apply(
                lambda x: ' '.join(
                    token.lemma_
                    for token in self.nlp(x)
                )
            )

        return text

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

def preprocess_text(
    df,
    column='text',
    orig=False,
    urls=True,
    mentions=True,
    non_alpha=True,
    repeated_chars=True,
    extra_whitespace=True,
    stop_words_removal=True,
    stemming_or_lemmatization=1,
    expand_contractions_flag=True):
    
    transformer = CustomTransformer(
        orig=orig,
        urls=urls,
        mentions=mentions,
        non_alpha=non_alpha,
        repeated_chars=repeated_chars,
        extra_whitespace=extra_whitespace,
        stop_words_removal=stop_words_removal,
        stemming_or_lemmatization=stemming_or_lemmatization,
        expand_contractions_flag=expand_contractions_flag
    )
    df[column] = df[column].apply(lambda x: ' '.join(x.split()[:MAX_TEXT_LENGTH]))
    df[column] = transformer.fit_transform(df[column])
    
    return df