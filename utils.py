"""
note: this code is used in bw2ar.py file
"""

#!/usr/bin/python
# -*- coding=utf-8 -*-
#---
# $Id: arabic.py,v 1.6 2003/04/22 17:18:22 elzubeir Exp $
#
# ------------
# Description:
# ------------
#
# Arabic codes
#
# (C) Copyright 2003, Arabeyes, Mohammed Elzubeir
# (C) Copyright 2019, Faris Abdullah Alasmary
# -----------------
# Revision Details:    (Updated by Revision Control System)
# -----------------
#  $Date: 2003/04/22 17:18:22 $
#  $Author: elzubeir $
#  $Revision: 1.6 $
#  $Source: /home/arabeyes/cvs/projects/duali/pyduali/pyduali/arabic.py,v $
#
#  This program is written under the BSD License.
#---
""" Constants for arabic """
import re
import unicodedata
COMMA = u'\u060C'
SEMICOLON = u'\u061B'
QUESTION = u'\u061F'
HAMZA = u'\u0621'
ALEF_MADDA = u'\u0622'
ALEF_HAMZA_ABOVE = u'\u0623'
WAW_HAMZA = u'\u0624'
ALEF_HAMZA_BELOW = u'\u0625'
YEH_HAMZA = u'\u0626'
ALEF = u'\u0627'
BEH = u'\u0628'
TEH_MARBUTA = u'\u0629'
TEH = u'\u062a'
THEH = u'\u062b'
JEEM = u'\u062c'
HAH = u'\u062d'
KHAH = u'\u062e'
DAL = u'\u062f'
THAL = u'\u0630'
REH = u'\u0631'
ZAIN = u'\u0632'
SEEN = u'\u0633'
SHEEN = u'\u0634'
SAD = u'\u0635'
DAD = u'\u0636'
TAH = u'\u0637'
ZAH = u'\u0638'
AIN = u'\u0639'
GHAIN = u'\u063a'
TATWEEL = u'\u0640'
FEH = u'\u0641'
QAF = u'\u0642'
KAF = u'\u0643'
LAM = u'\u0644'
MEEM = u'\u0645'
NOON = u'\u0646'
HEH = u'\u0647'
WAW = u'\u0648'
ALEF_MAKSURA = u'\u0649'
YEH = u'\u064a'
MADDA_ABOVE = u'\u0653'
HAMZA_ABOVE = u'\u0654'
HAMZA_BELOW = u'\u0655'
ZERO = u'\u0660'
ONE = u'\u0661'
TWO = u'\u0662'
THREE = u'\u0663'
FOUR = u'\u0664'
FIVE = u'\u0665'
SIX = u'\u0666'
SEVEN = u'\u0667'
EIGHT = u'\u0668'
NINE = u'\u0669'
PERCENT = u'\u066a'
DECIMAL = u'\u066b'
THOUSANDS = u'\u066c'
STAR = u'\u066d'
MINI_ALEF = u'\u0670'
ALEF_WASLA = u'\u0671'
FULL_STOP = u'\u06d4'
BYTE_ORDER_MARK = u'\ufeff'

# Diacritics
FATHATAN = u'\u064b'
DAMMATAN = u'\u064c'
KASRATAN = u'\u064d'
FATHA = u'\u064e'
DAMMA = u'\u064f'
KASRA = u'\u0650'
SHADDA = u'\u0651'
SUKUN = u'\u0652'

#Ligatures
LAM_ALEF = u'\ufefb'
LAM_ALEF_HAMZA_ABOVE = u'\ufef7'
LAM_ALEF_HAMZA_BELOW = u'\ufef9'
LAM_ALEF_MADDA_ABOVE = u'\ufef5'
SIMPLE_LAM_ALEF = u'\u0644\u0627'
SIMPLE_LAM_ALEF_HAMZA_ABOVE = u'\u0644\u0623'
SIMPLE_LAM_ALEF_HAMZA_BELOW = u'\u0644\u0625'
SIMPLE_LAM_ALEF_MADDA_ABOVE = u'\u0644\u0622'


HARAKAT_PAT = re.compile(u"["+u"".join([FATHATAN, DAMMATAN, KASRATAN,
                                        FATHA, DAMMA, KASRA, SUKUN,
                                        SHADDA])+u"]")
HAMZAT_PAT = re.compile(u"["+u"".join([WAW_HAMZA, YEH_HAMZA])+u"]")
ALEFAT_PAT = re.compile(u"["+u"".join([ALEF_MADDA, ALEF_HAMZA_ABOVE,
                                       ALEF_HAMZA_BELOW, HAMZA_ABOVE,
                                       HAMZA_BELOW])+u"]")
LAMALEFAT_PAT = re.compile(u"["+u"".join([LAM_ALEF,
                                          LAM_ALEF_HAMZA_ABOVE,
                                          LAM_ALEF_HAMZA_BELOW,
LAM_ALEF_MADDA_ABOVE])+u"]")

def normalize_ligatures(text):
    for src, dst in (
        (u'\ufefb', SIMPLE_LAM_ALEF),
        (u'\ufefc', SIMPLE_LAM_ALEF),
        (u'\ufef7', SIMPLE_LAM_ALEF_HAMZA_ABOVE),
        (u'\ufef8', SIMPLE_LAM_ALEF_HAMZA_ABOVE),
        (u'\ufef9', SIMPLE_LAM_ALEF_HAMZA_BELOW),
        (u'\ufefa', SIMPLE_LAM_ALEF_HAMZA_BELOW),
        (u'\ufef5', SIMPLE_LAM_ALEF_MADDA_ABOVE),
        (u'\ufef6', SIMPLE_LAM_ALEF_MADDA_ABOVE),
    ):
        text = text.replace(src, dst)
    return text

DECOMPOSED_HAMZA_PAT = re.compile(u"([{0}{1}{2}])([{3}-{4}{5}]*)([{6}{7}{8}])".format(
    ALEF, WAW, YEH, FATHATAN, SUKUN, MINI_ALEF, MADDA_ABOVE, HAMZA_ABOVE, HAMZA_BELOW))

def compose_hamza(text):
    """Join a hamza or madda stored as a separate character with its letter, e.g. alef + hamza above"""
    def join(match):
        letter, marks, sign = match.groups()
        composed = unicodedata.normalize('NFC', letter + sign)
        return composed + marks if len(composed) == 1 else match.group(0)
    return DECOMPOSED_HAMZA_PAT.sub(join, text)

def strip_tashkeel(text):
    text = HARAKAT_PAT.sub('', text)
    text = re.sub(u"[\u064E\u0653\u0654\u0655\u0670]", "", text, flags=re.UNICODE)
    text = re.sub(u"[\u0671]", ALEF, text, flags=re.UNICODE) # normalize alef wasla to bare alef
    return text

def strip_tatweel(text):
    return re.sub(u'[%s]' % TATWEEL, '', text)

VOWEL_MARKS = FATHATAN + DAMMATAN + KASRATAN + FATHA + DAMMA + KASRA + SUKUN
LETTER_MARKS_PAT = re.compile(u"([^{0}])([{0}]*)".format(
    VOWEL_MARKS + SHADDA + MINI_ALEF + MADDA_ABOVE + HAMZA_ABOVE + HAMZA_BELOW))

def split_letters_and_marks(word):
    """Split a word into [letter, marks] pairs, e.g. [[m, damma], [H, ""], ...]"""
    return [list(pair) for pair in LETTER_MARKS_PAT.findall(word)]

def merge_word_tashkeel(user_word, predicted_word):
    """
    Combine the user's tashkeel with the predicted tashkeel of the same word, letter by letter.

    - A letter on which the user wrote a vowel, tanwin or sukun keeps exactly what the user wrote.
    - Any other letter takes the predicted marks, plus the shadda or dagger alif that the user wrote.
    - Exception: a bare alef, waw or yeh stays bare when it lengthens a vowel that the user wrote and
      the model predicted differently, because the prediction for it belongs to another reading.
    """
    user = split_letters_and_marks(user_word)
    pred = split_letters_and_marks(predicted_word)
    if [letter for letter, _ in user] != [letter for letter, _ in pred]:
        return user_word

    has_vowel = lambda marks: any(m in VOWEL_MARKS for m in marks)

    # Fathatan is written either on the final alef or on the letter before it. The models write it
    # before the alef, so follow that, and never let the word end up with two of them.
    if len(user) > 1 and user[-1][0] in (ALEF, ALEF_MAKSURA):
        before, last = user[-2], user[-1]
        if FATHATAN in last[1] and FATHATAN not in pred[-1][1] and not has_vowel(before[1]):
            # fathatan typed on the alef says nothing about shadda on the letter before it
            shadda = SHADDA if SHADDA in before[1] + pred[-2][1] else ''
            before[1] = before[1].replace(SHADDA, '') + shadda + FATHATAN
            last[1] = last[1].replace(FATHATAN, '')
        if FATHATAN in before[1]:
            pred[-1][1] = ''

    long_vowels = {ALEF: FATHA, WAW: DAMMA, YEH: KASRA}
    merged = []
    for i, ((letter, user_marks), (_, pred_marks)) in enumerate(zip(user, pred)):
        if not user_marks:
            vowel = long_vowels.get(letter)
            lengthens_user_vowel = i > 0 and vowel and vowel in user[i-1][1] and vowel not in pred[i-1][1]
            marks = '' if lengthens_user_vowel else pred_marks
        elif has_vowel(user_marks):
            marks = user_marks
        else:
            shadda = SHADDA if SHADDA in user_marks + pred_marks else ''
            # a letter with shadda or dagger alif cannot carry sukun
            vowel = ''.join(m for m in pred_marks if m in VOWEL_MARKS and m != SUKUN)
            hamza = ''.join(m for m in user_marks if m in (MADDA_ABOVE, HAMZA_ABOVE, HAMZA_BELOW))
            dagger = MINI_ALEF if MINI_ALEF in user_marks else ''
            marks = hamza + shadda + vowel + dagger
        merged.append(letter + marks)
    return ''.join(merged)

# remove Tashkeel + Tatweel + normalize ligatures + remove non-Arabic chars
def remove_non_arabic(text):
    text = compose_hamza(normalize_ligatures(text))
    text = strip_tashkeel(text)
    text = strip_tatweel(text)
    return ' '.join(re.sub(u"[^\u0621-\u063A\u0641-\u064A ]", " ", text, flags=re.UNICODE).split())

def extract_diacritized_tokens(raw_text):
    """Return list of (base_word, original_voweled_word_or_None) for Arabic words in raw_text."""
    text = compose_hamza(normalize_ligatures(strip_tatweel(raw_text)))
    tokens = re.findall(u"[\u0621-\u063A\u0641-\u0655\u0670\u0671]+", text, flags=re.UNICODE)
    pairs = []
    for tok in tokens:
        base = strip_tashkeel(tok)
        if not base:
            continue
        has_marks = bool(HARAKAT_PAT.search(tok) or u"\u0670" in tok)
        pairs.append((base, tok.replace(u"\u0671", u"\u0627") if has_marks else None))
    return pairs

def merge_user_tashkeel(raw_text, predicted_text):
    """Merge user-supplied diacritics into the prediction when base words align."""
    pairs = extract_diacritized_tokens(raw_text)
    if not any(v is not None for _, v in pairs):
        return predicted_text
    pred_words = predicted_text.split()
    if len(pred_words) != len(pairs):
        return predicted_text
    merged = []
    for (base, user_voweled), pred_w in zip(pairs, pred_words):
        if user_voweled is not None and strip_tashkeel(pred_w) == base:
            merged.append(merge_word_tashkeel(user_voweled, pred_w))
        else:
            merged.append(pred_w)
    return " ".join(merged)

def allowed_tashkeel(tokenizer, raw_text, letter_ids):
    """
    Find which tashkeel the model may predict for each letter, given what the user already wrote

    Args:
        tokenizer: PyTorch or ONNX TashkeelTokenizer
        raw_text (str): Text as the user wrote it
        letter_ids (list): Encoded letters of the same text, including BOS, EOS and padding

    Returns:
        list: For each letter, a list of booleans over tokenizer.tashkeel_list
    """
    tashkeel_list = tokenizer.tashkeel_list
    allowed = [[True] * len(tashkeel_list) for _ in letter_ids]

    def allow_only(i, *names):
        allowed[i] = [name in names for name in tashkeel_list]

    words = [voweled or base for base, voweled in extract_diacritized_tokens(raw_text)]
    text = re.sub(u"[\u0653-\u0655]", "", " ".join(words))
    letters, tashkeel = tokenizer.encode(text, test_match=False)
    letters, tashkeel = letters.tolist(), tashkeel.tolist()
    if letters != letter_ids[:len(letters)]:
        return allowed

    letters = [tokenizer.letters[i] for i in letters]
    marks = [tashkeel_list[i] for i in tashkeel]
    unmarked = tokenizer.no_tashkeel_tag
    for i in range(1, len(letters) - 1):  # skip BOS and EOS
        ends_word = letters[i + 1] in (' ', '<EOS>')
        if letters[i] in ('A', 'Y') and ends_word and marks[i] == 'F' and marks[i - 1] in (unmarked, '~'):
            # fathatan typed on a final alef: the models write it on the letter before the alef
            allow_only(i, unmarked)
            if marks[i - 1] == '~':
                allow_only(i - 1, '<SFF>')
            else:
                allow_only(i - 1, 'F', '<SFF>')
        elif marks[i] == '~':
            allow_only(i, '~', *tokenizer.tags)  # shadda without a vowel: the model chooses the vowel
        elif marks[i] != unmarked:
            allow_only(i, marks[i])
    return allowed
