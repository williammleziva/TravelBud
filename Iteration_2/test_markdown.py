import unittest
from unittest.mock import patch

with patch("dotenv.load_dotenv"):
    from app import chat_markdown


class MarkdownTableTest(unittest.TestCase):
    def test_table_renders_cells_and_escapes_html(self):
        markdown = (
            "| Airline | Depart | Price |\n"
            "|---|---|---|\n"
            "| **British Airways** | Apr 15 | $407 |\n"
            "| <script>alert('x')</script> | Apr 16 | $500 |\n"
        )
        rendered = str(chat_markdown(markdown))

        self.assertIn("<table>", rendered)
        self.assertIn("<th>Airline</th>", rendered)
        self.assertIn("<strong>British Airways</strong>", rendered)
        self.assertIn("<td>$407</td>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertNotIn("<script>", rendered)


if __name__ == "__main__":
    unittest.main()
