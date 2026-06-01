import unittest

from research.masking_image import normalize_spectro_rows


class SpectroConversionTest(unittest.TestCase):
    def test_normalizes_sparse_spectro_rows_with_forward_fill(self):
        rows = [
            ["Sampel", "Gambar", "Berat", "volume", "FP", "A665", "A649", "Klorofil total", "Klorofil total (konversi)"],
            ["T1B1", "Image_0001.tif", "0.072", "5", "5", "0.225", "0.117", "3.7125", "2.7671875"],
            ["", "Image_0002.tif", "", "", "", "", "", "", ""],
            ["T1B2", "Image_0003.tif", "0.073", "5", "5", "0.303", "0.097", "3.7883", "2.90104785"],
        ]

        df = normalize_spectro_rows(rows)

        self.assertEqual(df["Sampel"].tolist(), ["T1B1", "T1B1", "T1B2"])
        self.assertEqual(df["gambar"].tolist(), ["Image_0001.tif", "Image_0002.tif", "Image_0003.tif"])
        self.assertEqual(df["Berat"].tolist(), [0.072, 0.072, 0.073])
        self.assertEqual(df["klorofil total"].tolist(), [3.7125, 3.7125, 3.7883])

    def test_finds_header_after_blank_rows(self):
        rows = [
            [],
            [],
            ["", "Sampel", "gambar", "Berat ", "Volume", "FP ", "A665", "A649", "klorofil total ", "klorofil total konversi"],
            ["", "T1B1", "Image_0001.tif", "0.075", "5", "5", "0.631", "0.267", "9.1891", "3.063033333"],
            ["", "", "Image_0002.tif", "", "", "", "", "", "", ""],
        ]

        df = normalize_spectro_rows(rows)

        self.assertEqual(df["Sampel"].tolist(), ["T1B1", "T1B1"])
        self.assertEqual(df["gambar"].tolist(), ["Image_0001.tif", "Image_0002.tif"])
        self.assertEqual(df["klorofil total konversi"].tolist(), [3.063033333, 3.063033333])

    def test_skips_repeated_header_rows(self):
        rows = [
            ["Sampel", "Gambar", "Berat", "volume", "FP", "A665", "A649", "Klorofil total", "Klorofil total (konversi)"],
            ["T1B1", "Image_0001.tif", "0.072", "5", "5", "0.225", "0.117", "3.7125", "2.7671875"],
            ["Sampel", "Gambar", "Berat", "volume", "FP", "A665", "A649", "Klorofil total", "Klorofil total (konversi)"],
            ["T2B1", "Image_0002.tif", "0.073", "5", "5", "0.303", "0.097", "3.7883", "2.90104785"],
        ]

        df = normalize_spectro_rows(rows)

        self.assertEqual(df["Sampel"].tolist(), ["T1B1", "T2B1"])
        self.assertEqual(df["gambar"].tolist(), ["Image_0001.tif", "Image_0002.tif"])


if __name__ == "__main__":
    unittest.main()
