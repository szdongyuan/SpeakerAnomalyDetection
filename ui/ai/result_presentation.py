"""Display precision is independent of numerical inference and threshold comparisons."""

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QApplication, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from base.ai.result_summary import score_text as workbench_score_text
from ui.ai import tr


class ResultLabelDelegate(QStyledItemDelegate):
    """Keep semantic colors visible when the row is selected by the user."""

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text = opt.text
        opt.text = ''
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        painter.setFont(opt.font)
        brush = index.data(Qt.ForegroundRole)
        painter.setPen(brush.color() if brush else QColor('#64748B'))
        rect = opt.rect.adjusted(4, 0, -4, 0)
        text = opt.fontMetrics.elidedText(text, Qt.ElideRight, rect.width())
        painter.drawText(rect, Qt.AlignCenter, text)
        painter.restore()


def report_summary(report):
    metrics = report['metrics']
    status = {
        'completed': tr('评估完成'),
        'partial': tr('评估结束'),
        'cancelled': tr('评估已取消'),
    }.get(report['status'], report['status'])
    counts = [tr('推理成功 {n} 条').format(n=metrics['succeeded'])]
    if metrics['failed']:
        counts.append(tr('失败 {n} 条').format(n=metrics['failed']))
    if metrics['unprocessed']:
        counts.append(tr('未处理 {n} 条').format(n=metrics['unprocessed']))

    execution = status + ' · ' + tr('，').join(counts)
    matrix = metrics['confusion_matrix']
    abnormal, normal = matrix['NG'], matrix['OK']
    abnormal_count, normal_count = sum(abnormal.values()), sum(normal.values())
    outcomes = []
    if abnormal_count:
        outcomes.append(tr('异常样本 {total} 条，检出 {detected} 条，漏检 {missed} 条').format(
            total=abnormal_count, detected=abnormal['NG'], missed=abnormal['OK']))
    if normal_count:
        outcomes.append(tr('正常样本 {total} 条，判对 {correct} 条，误报 {false_alarm} 条').format(
            total=normal_count, correct=normal['OK'], false_alarm=normal['NG']))
    if metrics['succeeded'] and not outcomes:
        outcomes.append(tr('推理成功的样本均未标注，无法统计准确率。'))
    return '\n'.join([execution, '    '.join(outcomes)]).rstrip()


def score_text(prediction):
    if 'threshold' in prediction:
        text = workbench_score_text(prediction)
        if prediction['score_kind'] == 'vote_count':
            return tr('{count} 票').format(count=text.removesuffix(' 票'))
        return text
    score = prediction['score']
    kind = prediction['score_kind']
    if kind in ('probability', 'vote_ratio'):
        if 0 < score < 0.0001:
            return '<0.01%'
        if 0.9999 < score < 1:
            return '>99.99%'
        return f'{score:.2%}'
    if kind == 'vote_count':
        return tr('{count} 票').format(count=f'{score:.0f}')
    if 0 < abs(score) < 0.0001:
        return '(-0.0001, 0)' if score < 0 else '(0, 0.0001)'
    return f'{score:.4f}'.rstrip('0').rstrip('.') if score else '0'


def color_result(item, state):
    colors = {'OK': ('#167044', '#EAF6EF'), 'NG': ('#B42318', '#FFF0ED')}
    foreground, background = colors.get(state, ('#64748B', '#FFFFFF'))
    item.setForeground(QColor(foreground))
    item.setBackground(QColor(background))
    font = item.font()
    font.setBold(state in colors)
    item.setFont(font)
    item.setTextAlignment(Qt.AlignCenter)
