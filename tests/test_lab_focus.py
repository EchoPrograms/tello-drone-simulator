"""Focus borders must sit outside alternating, selected and hovered rows."""

from unittest import TestCase

from PySide6.QtTest import QTest

from lab_style import DARK, LIGHT, Q, W, theme


class FocusBorder(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def test_list_and_table_keep_an_unbroken_focus_border(self):
        self.addCleanup(theme, False)
        for light, palette in ((False, DARK), (True, LIGHT)):
            theme(light)
            window = W.QWidget()
            self.addCleanup(window.close)
            layout = W.QVBoxLayout(window)
            items = W.QListWidget()
            items.addItems(["Arrow", "Column", "Diamond", "Echelon", "Square", "Wave"])
            table = W.QTableWidget(8, 2)
            for widget in (items, table):
                widget.setAlternatingRowColors(True)
                layout.addWidget(widget)
            window.resize(224, 400)
            window.show()
            window.activateWindow()
            self.app.processEvents()
            for widget in (items, table):
                widget.clearFocus()
                self.app.processEvents()
                viewport = widget.viewport()
                bounds = viewport.geometry()
                widget.setFocus(Q.Qt.TabFocusReason)
                QTest.mouseClick(viewport, Q.Qt.LeftButton, pos=Q.QPoint(20, 42))
                QTest.mouseMove(viewport, Q.QPoint(20, 75))
                self.app.processEvents()
                self.assertTrue(widget.hasFocus())
                self.assertEqual(viewport.geometry(), bounds)
                image = widget.grab().toImage()
                for x in (0, image.width() - 1):
                    colors = {image.pixelColor(x, y).name() for y in range(bounds.top(), bounds.bottom() + 1)}
                    self.assertEqual(colors, {palette["focus"]})
            window.close()
