export type DataSourceMode = "mock" | "api";

export interface ModelSummary {
  id: string;
  name: string;
  owner: "A" | "B" | "C";
  estimator: string;
  scoreType: "probability_uncalibrated" | "decision_score";
  status: "completed_val" | "planned";
  metrics: Record<string, number | null>;
}

export interface SampleRecord {
  id: string;
  entity: "post" | "comment";
  postId: string;
  split: "train" | "validation";
  textBasic: string;
  textClean: string;
  labels: {
    topicOrRole: string;
    sentiment: string;
    isSpam: "0" | "1";
  };
}

export const DATASET_OVERVIEW = {
  source: "mock" as DataSourceMode,
  datasetVersion: "csv-77e7dc2e929b",
  postsTotal: 953,
  commentsTotal: 3234,
  splitGroups: 934,
  splits: {
    post: { train: 667, validation: 141, test: 145 },
    comment: { train: 2300, validation: 475, test: 459 },
  },
  testLocked: true,
};

export const TASK_LIST = [
  { id: "post_topic", label: "Post Topic", entity: "post", classes: 6 },
  { id: "post_sentiment", label: "Post Sentiment", entity: "post", classes: 3 },
  { id: "post_spam", label: "Post Spam", entity: "post", classes: 2 },
  { id: "comment_role", label: "Comment Role", entity: "comment", classes: 4 },
  { id: "comment_sentiment", label: "Comment Sentiment", entity: "comment", classes: 3 },
  { id: "comment_spam", label: "Comment Spam", entity: "comment", classes: 2 },
] as const;

/**
 * Owner C metrics come from real Validation runs on feat/c-tree-forest and feat/c-random-forest.
 * Owner A/B slots are marked planned (null) until registry aggregation (Gate G2/G3).
 */
export const MODEL_MATRIX: ModelSummary[] = [
  {
    id: "decision_tree",
    name: "Decision Tree",
    owner: "C",
    estimator: "DecisionTreeClassifier",
    scoreType: "probability_uncalibrated",
    status: "completed_val",
    metrics: {
      post_topic: 0.51,
      post_sentiment: 0.484,
      post_spam: 0.8491,
      comment_role: 0.6901,
      comment_sentiment: 0.4754,
      comment_spam: 0.799,
    },
  },
  {
    id: "random_forest",
    name: "Random Forest",
    owner: "C",
    estimator: "RandomForestClassifier",
    scoreType: "probability_uncalibrated",
    status: "completed_val",
    metrics: {
      post_topic: 0.6155,
      post_sentiment: 0.427,
      post_spam: 0.9126,
      comment_role: 0.631,
      comment_sentiment: 0.5071,
      comment_spam: 0.8325,
    },
  },
  {
    id: "naive_bayes",
    name: "Naive Bayes",
    owner: "A",
    estimator: "MultinomialNB",
    scoreType: "probability_uncalibrated",
    status: "planned",
    metrics: {
      post_topic: null,
      post_sentiment: null,
      post_spam: null,
      comment_role: null,
      comment_sentiment: null,
      comment_spam: null,
    },
  },
  {
    id: "knn",
    name: "KNN",
    owner: "A",
    estimator: "KNeighborsClassifier",
    scoreType: "probability_uncalibrated",
    status: "planned",
    metrics: {
      post_topic: null,
      post_sentiment: null,
      post_spam: null,
      comment_role: null,
      comment_sentiment: null,
      comment_spam: null,
    },
  },
  {
    id: "logistic_regression",
    name: "Logistic Regression",
    owner: "B",
    estimator: "LogisticRegression",
    scoreType: "probability_uncalibrated",
    status: "planned",
    metrics: {
      post_topic: null,
      post_sentiment: null,
      post_spam: null,
      comment_role: null,
      comment_sentiment: null,
      comment_spam: null,
    },
  },
  {
    id: "svm",
    name: "Linear SVM",
    owner: "B",
    estimator: "LinearSVC",
    scoreType: "decision_score",
    status: "planned",
    metrics: {
      post_topic: null,
      post_sentiment: null,
      post_spam: null,
      comment_role: null,
      comment_sentiment: null,
      comment_spam: null,
    },
  },
];

export const SAMPLE_RECORDS: SampleRecord[] = [
  {
    id: "P0010",
    entity: "post",
    postId: "P0010",
    split: "train",
    textBasic: "Mn ơi có ai năm trước học lập trình python có đề thi không ạ cho e xin với",
    textClean: "mọi người ơi có ai năm trước học lập trình python có đề thi không ạ cho em xin với",
    labels: { topicOrRole: "study", sentiment: "neutral", isSpam: "0" },
  },
  {
    id: "P0042",
    entity: "post",
    postId: "P0042",
    split: "validation",
    textBasic: "Cho mình hỏi khi nào mở đăng ký hp học kỳ hè và đóng hp qua cổng nào ạ?",
    textClean: "Cho mình hỏi khi nào mở đăng ký học phần học kỳ hè và đóng học phí qua cổng nào ạ?",
    labels: { topicOrRole: "academic_affairs", sentiment: "neutral", isSpam: "0" },
  },
  {
    id: "C0118",
    entity: "comment",
    postId: "P0042",
    split: "validation",
    textBasic: "Theo thông báo pđt thì tuần sau mở đăng ký trên trang online nha bạn",
    textClean: "Theo thông báo phòng đào tạo thì tuần sau mở đăng ký trên trang online nha bạn",
    labels: { topicOrRole: "answer", sentiment: "neutral", isSpam: "0" },
  },
  {
    id: "C0209",
    entity: "comment",
    postId: "P0010",
    split: "train",
    textBasic: "Ib zalo [PHONE] nhận làm bài tập giá rẻ 100k",
    textClean: "nhắn tin zalo [PHONE] nhận làm bài tập giá rẻ 100k",
    labels: { topicOrRole: "other_opinion", sentiment: "neutral", isSpam: "1" },
  },
];

export const TOPIC_DISTRIBUTION = [
  { label: "study", count: 283, pct: 29.7 },
  { label: "academic_affairs", count: 282, pct: 29.6 },
  { label: "buying_selling", count: 211, pct: 22.1 },
  { label: "daily_life", count: 124, pct: 13.0 },
  { label: "events", count: 31, pct: 3.3 },
  { label: "other", count: 22, pct: 2.3 },
];

export const COMMENT_ROLE_DISTRIBUTION = [
  { label: "other_opinion", count: 1892, pct: 58.5 },
  { label: "answer", count: 1002, pct: 31.0 },
  { label: "follow_up_question", count: 280, pct: 8.7 },
  { label: "thank_you", count: 60, pct: 1.8 },
];
