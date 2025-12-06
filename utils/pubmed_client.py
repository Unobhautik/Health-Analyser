import requests
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional
from Bio import Entrez
import time


class PubMedClient:
    def __init__(self, email: str, api_key: Optional[str] = None):
        self.email = email
        self.api_key = api_key
        Entrez.email = email
        if api_key:
            Entrez.api_key = api_key

        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    def search_articles(self, query: str, max_results: int = 10) -> List[str]:
        """Search PubMed for articles and return PMIDs"""
        try:
            handle = Entrez.esearch(
                db="pubmed",
                term=query,
                retmax=max_results,
                sort="relevance"
            )
            search_results = Entrez.read(handle)
            handle.close()

            return search_results["IdList"]
        except Exception as e:
            print(f"Error searching PubMed: {e}")
            return []

    def fetch_article_details(self, pmids: List[str]) -> List[Dict]:
        """Fetch detailed information for given PMIDs"""
        if not pmids:
            return []

        articles = []

        try:
            # Fetch summaries
            handle = Entrez.esummary(db="pubmed", id=",".join(pmids))
            summaries = Entrez.read(handle)
            handle.close()

            # Fetch abstracts
            handle = Entrez.efetch(
                db="pubmed",
                id=",".join(pmids),
                rettype="abstract",
                retmode="xml"
            )
            abstracts_xml = handle.read()
            handle.close()

            # Parse abstracts XML
            root = ET.fromstring(abstracts_xml)
            abstract_dict = {}

            for article in root.findall(".//PubmedArticle"):
                pmid_elem = article.find(".//PMID")
                abstract_elem = article.find(".//AbstractText")

                if pmid_elem is not None and abstract_elem is not None:
                    pmid = pmid_elem.text
                    abstract = abstract_elem.text or ""
                    abstract_dict[pmid] = abstract

            # Combine summaries and abstracts
            for summary in summaries:
                pmid = str(summary['Id'])
                article_data = {
                    'pmid': pmid,
                    'title': summary.get('Title', ''),
                    'authors': summary.get('AuthorList', ''),
                    'journal': summary.get('FullJournalName', ''),
                    'pub_date': summary.get('PubDate', ''),
                    'abstract': abstract_dict.get(pmid, ''),
                    'doi': summary.get('DOI', ''),
                    'url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                }
                articles.append(article_data)

        except Exception as e:
            print(f"Error fetching article details: {e}")

        return articles

    def search_and_fetch(self, query: str, max_results: int = 10) -> List[Dict]:
        """Combined search and fetch operation"""
        pmids = self.search_articles(query, max_results)
        if pmids:
            time.sleep(0.5)  # Rate limiting
            return self.fetch_article_details(pmids)
        return []

    def get_drug_interactions(self, drug_name: str) -> List[Dict]:
        """Search for drug interaction information"""
        query = f"{drug_name} AND (drug interaction OR contraindication OR adverse effect)"
        return self.search_and_fetch(query, max_results=5)

    def get_disease_info(self, disease: str) -> List[Dict]:
        """Search for disease information"""
        query = f"{disease} AND (pathophysiology OR diagnosis OR treatment OR epidemiology)"
        return self.search_and_fetch(query, max_results=8)