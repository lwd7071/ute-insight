import unittest

from ml.training.v5_positive_pool import ordered_positive_pool, positive_dose


def synthetic(key, group, text, label="positive", eligible="1"):
    return {"post_id": key, "split_group_id": group, "text_basic": text, "sentiment": label,
            "is_synthetic": "1", "split": "train_augmentation_only", "sentiment_eligible": eligible}


class PositivePoolTests(unittest.TestCase):
    def test_pool_filters_labels_group_overlap_duplicates_and_caps(self):
        real = [{"text_basic": "Cảm ơn đội tình nguyện đã giúp mình sửa xe!", "split": "train"}]
        rows = [
            synthetic("real-dup", "r", "CẢM ƠN đội tình nguyện đã giúp mình sửa xe"),
            synthetic("blocked", "held", "Mình rất vui với kết quả cuộc thi sáng qua"),
            synthetic("conflict+", "c", "Bữa sinh hoạt hôm nay thật nhiều kỷ niệm"),
            synthetic("conflict-", "d", "Bữa sinh hoạt hôm nay thật nhiều kỷ niệm!", label="neutral"),
            synthetic("ineligible", "e", "Mình trân trọng buổi hướng dẫn làm đồ án", eligible="0"),
            synthetic("first", "g", "Mình mừng vì đã hoàn thành đề tài đúng hạn"),
            synthetic("other", "g", "Câu lạc bộ tổ chức chuyến đi tuyệt vời"),
        ]
        selected, stats = ordered_positive_pool(rows, real, {"held"})
        self.assertEqual(len(selected), 1)
        for reason in ("real_fit_duplicate", "held_group", "synthetic_label_conflict", "ineligible", "group_cap"):
            self.assertEqual(stats[reason], 1)
        self.assertEqual(stats["input_positive"], 6)

    def test_near_duplicate_and_permutation_are_stable(self):
        common = "Mình rất vui vì nhóm đã hoàn thành bài thuyết trình sau nhiều buổi tập ở thư viện"
        rows = [synthetic("a", "a", common), synthetic("b", "b", common + " nha")]
        selected, stats = ordered_positive_pool(rows, [], set())
        reverse, result = ordered_positive_pool(rows[::-1], [], set())
        self.assertEqual(selected, reverse)
        self.assertEqual(stats, result)
        self.assertEqual(stats["synthetic_duplicate"], 1)

    def test_dose_reports_actual_pool_limit(self):
        rows = list(range(130))
        self.assertEqual([len(positive_dose(rows, 135, x)) for x in (0, 25, 50, 75, 100)],
                         [0, 34, 68, 101, 130])

    def test_validation_cannot_supply_dedup_text(self):
        with self.assertRaisesRegex(ValueError, "Train rows only"):
            ordered_positive_pool([], [{"split": "validation", "text_basic": "held-only words"}], set())
