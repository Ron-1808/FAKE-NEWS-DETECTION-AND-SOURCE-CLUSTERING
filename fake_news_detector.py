from bert_predict import predict_news
from heuristic_checker import heuristic_check, credibility_decision
from clustering_module import cluster_news


def detect_news(news_text):

    print("\nAnalyzing news...\n")

    # BERT prediction
    bert_result = predict_news(news_text)

    print("BERT Prediction:", bert_result)

    # heuristic verification
    score, trusted, links = heuristic_check(news_text)

    heuristic_result = credibility_decision(score)

    print("\nHeuristic Result:", heuristic_result)

    print("\nTrusted Sources Found:")

    for link in trusted:
        print(link)

    # clustering
    clusters = cluster_news([news_text])

    print("\nCluster Analysis:", clusters)

    print("\nFinal Decision:")

    if bert_result == "REAL" and score >= 2:
        print("News is likely REAL")

    elif bert_result == "FAKE" and score < 2:
        print("News is likely FAKE")

    else:
        print("News is SUSPICIOUS and requires manual verification")


if __name__ == "__main__":

    news = input("Enter news headline:\n")

    detect_news(news)