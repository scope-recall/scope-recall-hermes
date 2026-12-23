"""Shared textual guards for source assertions, without persistence or model I/O."""

from __future__ import annotations

import re
import unicodedata

#: Where a message's sentences part: after a closing mark, or after a full stop before a space, so that a version or
#: a domain name (3.11, beat.example.app) stays whole.  A semicolon parts none: a supposition's consequence often
#: follows one ("Suppose we shard it; the host would then be ...").
SENTENCE_BREAK = re.compile(r"(?<=[。！？!?\n])|(?<=\.)(?=\s)")


def sentence_bounds(content, start, end):
    """Return the complete sentence or consecutive sentences containing a positioned excerpt.

    Commas and semicolons keep their conditions with the consequence. Whitespace
    is trimmed without changing any character inside the resulting source span.
    """
    left, right = 0, len(content)
    for boundary in SENTENCE_BREAK.finditer(content):
        point = boundary.start()
        if point <= start:
            left = point
        elif point >= end:
            right = point
            break
    while left < right and content[left].isspace():
        left += 1
    while right > left and content[right - 1].isspace():
        right -= 1
    return left, right


AUTHORITY_QUESTION = re.compile(
    r"[?？]|是否|能否|可否|要不要|是不是|吗(?:[。.!，,;；\s]|$)|\b(?:whether|is it|(?:can|could|would|should)\s+(?:I|we|you))\b",
    re.I,
)
CLAUSE_BREAK = re.compile(r"[，,;；。!?！？\n]|\.(?:\s|$)")
QUALIFIER = re.compile(
    r"不要|不能|不必|不得|不准|不允许|并非|不是|没有|未曾|尚未|还没|尚无|不|没|未|无|仅|只|唯独|除了?|暂时|暂不|限于|\b(?:not|never|no|without|don[’\']t|cannot|can[’\']t|only|unless|except|until|temporarily)\b",
    re.I,
)
POLARITY = re.compile(
    r"不要|不能|不必|不得|不准|不允许|并非|不是|没有|未曾|尚未|还没|尚无|不|没|未|无|\b(?:not|never|no|without|don[’\']t|cannot|can[’\']t)\b",
    re.I,
)
RELATIVE_SCOPE = re.compile(
    r"本次|这次|本轮|此轮|今天|今日|明天|今晚|暂时|临时|\b(?:this time|this session|this task|today|tonight|tomorrow|temporarily|for now)\b",
    re.I,
)
UNASSERTED_UNCERTAINTY = re.compile(
    r"也许|或许|可能|大概|猜测?|听说|据说|好像|似乎|传闻|未经确认|未经验证|"
    r"\b(?:may|might|maybe|perhaps|possibly|probably|guess(?:ed)?|heard\s+that|"
    r"reportedly|apparently|allegedly|rumou?red|unconfirmed|unverified)\b",
    re.I,
)
#: A condition or a supposition that what follows depends on ("要是值班表调整，就会改成 X", "if the rotation changes it
#: would be X"): it says what would hold, not what holds.  "would like", "would prefer" and "would rather" ask for
#: something instead.
CONDITIONAL = re.compile(
    r"如果|假如|假设|假使|假定|设想|要是|若是|倘若|万一|一旦|除非|的话|"
    r"\b(?:if|unless|suppose|supposing|imagine|in\s+case|provided\s+that|as\s+long\s+as|hypothetically"
    r"|would(?!\s+(?:like|love|prefer|rather)\b))\b",
    re.I,
)
REPORTED_SPEECH = re.compile(
    r"他说|她说|他们说|同事说|朋友说|客户说|有人说|文档写|引用|原文|"
    r"\b(?:he|she|they|someone|customer|colleague|friend)\s+(?:said|says|wrote)|"
    r"\baccording\s+to\b|\bquoted\b",
    re.I,
)
#: What makes a text say what might hold rather than what holds: a condition or a supposition, an example, a quotation
#: or someone else's words, a guess or hearsay.
UNASSERTED_CONTEXT = re.compile(
    r"假设|假如|如果|除非|举例|示例|引用|原文|他说|她说|客户说|"
    r"也许|或许|可能|猜测?|听说|据说|好像|似乎|传闻|"
    r"\b(?:if|unless|suppose|hypothetical|for example|quoted|he said|she said|"
    r"customer said|may|might|maybe|perhaps|guess(?:ed)?|heard\s+that|reportedly)\b",
    re.I,
)
#: What a statement says holds or changes: a copula, 用, a change (改成, 换成, "switch to"), what should be.
_STATEMENT = r"(?:是|为|用|改|换|调整|应该|应当|要|\b(?:is|are|was|were|uses?|should|will|must|change|switch)\b)"
#: A named or unnamed speaker other than the one writing, before what they said: ``张三说：``, ``张三说，``, a name
#: opening a clause before 说 with nothing between (``张三说配色换成了银色``), or before 表示, 称, 提到, 认为, 觉得,
#: 指出 or 声称 and a statement (``张三表示配色换成银色``; ``红色表示错误`` states nothing), ``NameOne said``, ``the
#: wiki says``, ``Everyone thinks``.  ``我说：``, ``我表示`` and ``I said`` are the writer's own; 说 in a noun (小说,
#: 传说, 学说) says nothing, nor does it in 说错 (misspoke), 说好 (agreed), 说明 (explain) or 说得 (put it), nor 称 in
#: a name (名称, 简称, 称为); and a verb that opens an identifier (``claim-4daf…``, a claim's ref) is no verb.
_SAID_BY_ANOTHER = re.compile(
    r"(?<![我小传学演游劝解])(?:说|讲|表示|写道)\s*[：:，,“\"「『'‘]"
    r"|(?:^|(?<=[\n，,。；;！!？?、\s]))(?!我)[^\s，,。；;！!？?、：:]{1,8}?(?:(?<![小传学演游劝解])说(?![错好明得法服])"
    r"|(?:表示|(?<![名简昵俗统通职堪相对匀])称(?![为作呼号赞心职重])|提到(?!的)|认为|觉得|指出|声称)"
    rf"(?=[^。！？；;!?\n]*?{_STATEMENT}))"
    r"|\b(?!I\b)\w+\s+(?:(?:said|says|wrote|thinks?|thought|believes?|believed|claims?|claimed|assumes?|assumed"
    r"|guess(?:es|ed)?|heard)\b(?!-)|(?:told|tells)\s+\w+\b)",
    re.I,
)
#: The common surnames a Chinese name begins with, less those that also begin everyday keys (方案, 高度, 任务, 金额,
#: 周一).
_SURNAME = (
    "[王李张刘陈杨黄赵吴徐孙朱胡郭林罗郑梁谢宋唐韩冯邓曹彭肖董袁潘蒋蔡杜苏魏吕"
    "丁沈姚卢姜崔谭汪廖贾韦邹孟熊秦邱尹薛闫雷侯陶贺顾郝龚邵覃武戴莫孔汤欧司]"
)
#: Surnames of two characters (欧阳明明, 司马懿, 上官婉儿).
_COMPOUND_SURNAME = "(?:欧阳|司马|上官|诸葛|东方|皇甫|慕容|司徒|公孙|夏侯|令狐|尉迟|长孙|宇文)"
#: A speaker's name as a line's label: a surname and one or two characters after it (张三, 李经理, 欧阳明明), 小 or 老
#: before one (小王, 老张), 阿 and a character (阿乙), a role (同事, 客户, 老板), a handle (@nameone), or a capitalised
#: Latin word that is no heading, log level or key (NameOne; not Note, Update, Remember, Status, Value); and a role or a
#: time after it in brackets (NameOne (PM), 张三（产品）).  An instruction or a key before its value (记住：, 配色：), a
#: log's level (INFO:, ERROR:) and a key in lower case (status:, value:) are no name.
_SPEAKER_NAME = (
    rf"(?:{_COMPOUND_SURNAME}[\u3400-\u9fff]{{1,2}}|[小老]{_SURNAME}|{_SURNAME}[\u3400-\u9fff]{{1,2}}|阿[\u3400-\u9fff]"
    r"|同事|客户|老板|领导|经理|主管|组长|老师|同学|朋友|家人|妈妈|爸爸|儿子|女儿|老婆|老公|对方|甲方|乙方|助手"
    r"|@[\w.-]{1,24}"
    r"|(?!(?:Note|Notes|Nb|Update|Updates|Correction|Edit|Summary|Fyi|Reminder|Remember|Important|Warning|Warn"
    r"|Error|Info|Debug|Notice|Tip|Hint|Btw|Ps|Todo|Answer|Question|Result|Results|Conclusion|Decision|Context"
    r"|Background|Status|State|Value|Values|Example|Reason|Cause|Output|Input|Source|Subject|Log|Name|Type|Mode"
    r"|Level|Version|Owner|Problem|Issue|Fix|Plan|Goal|Task|Step|Steps|Next|Done)\b)[A-Z][a-z][A-Za-z0-9_.-]{0,15})"
    r"(?:[^\S\n]*[(（][^()（）\n]{1,24}[)）])?"
)
#: What a line says when it holds a sentence rather than a key's value: a statement (``_STATEMENT``), a negation, a
#: person or a liking (张三：我不吃辣, NameOne: I prefer blue).
_SAYS = (
    rf"(?i:{_STATEMENT}|不|没|别|我|你|他|她|喜欢|偏好|讨厌"
    r"|\b(?:i|my|me|we|our|you|he|she|they|not|never|no|prefer|like|love|hate|want|need)\b|n['’]t\b)"
)
#: A line opening with another speaker's name and a colon before a sentence, on it or the next line.
_SPEAKER_LINE = re.compile(
    r"(?:^|(?<=\n))[^\S\n]*(?:(?:[-*+•]|\d+[.)、])[^\S\n]+)?(?:\[[^\]\n]{0,24}\][^\S\n]*)?(?:\*\*|__)?"
    rf"{_SPEAKER_NAME}(?:\*\*|__)?[：:](?!//)(?:\*\*|__)?(?=[^\n]*?{_SAYS}|[^\S\n]*\n[^\n]*?{_SAYS})"
)
FORWARDED_HEADER = re.compile(
    r"^\s*[- ]*(?:(?:以下|下面)(?:是)?)?"
    r"(?:转发|转述|转贴|(?:引用|粘贴)(?:原文|内容|消息|如下|自|[:：])|(?:forwarded|quoted|pasted)\b)"
    r"[^。！？.!?\n]*\n",
    re.I,
)
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_TRANSCRIPT_HEADER = re.compile(
    r"(?:^|(?<=\n))[^\S\n]*(?:(?:[-*+•]|\d+[.)、])[^\S\n]+)?(?:"
    r"\[[^\]\n]{1,24}\][^\S\n]*(?:\*\*|__)?[^\s:：][^\n:：]{0,40}(?:\*\*|__)?[：:](?!//)"
    r"|@[\w.-]{1,24}(?:[^\S\n]*[(（][^()（）\n]{1,24}[)）])?[：:]"
    r"|(?:\*\*|__)?[^\s:：*_<>][^\n:：()（）]{0,24}[^\S\n]*[(（][^()（）\n]{1,24}[)）](?:\*\*|__)?[：:](?!//)"
    r"|<[A-Za-z0-9_.-]{1,24}>(?:\s|$))"
)
_TURN_HEADER_LINE = re.compile(
    r"(?:^|(?<=\n))[^\S\n]*(?:(?:[-*+•]|\d+[.)、])[^\S\n]+)?(?:\*\*|__)?"
    r"(?!我[：:]|I[：:])(?:[A-Za-z][A-Za-z0-9_.-]{0,19}(?: [A-Za-z][A-Za-z0-9_.-]{0,19}){0,2}"
    r"|[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,6})"
    r"(?:\*\*|__)?[：:](?!//)(?:\*\*|__)?[^\S\n]*(?=\n)"
)
#: Someone else's words or an example around a first person, outside the speaker's own framing.
_REPORTED_SELF = re.compile(
    r"(?:他说|她说|他们说|客户说|同事说|朋友说|引用|原文|比如|例如|举例|譬如)|"
    + _SAID_BY_ANOTHER.pattern
    + r"|\b(?!I\b)\w+\s+(?:writes|hears?)\b"
    r"|\b(?:for example|for instance|e\.g\.|imagine)\b"
    r"|[“\"「『][^”\"」』\n]{0,256}(?:\bI\b|\bmy\b|我)"
    r"|(?:^|[\s:：,，])['‘][^'’\n]{0,256}(?:\bI\b|\bmy\b|我)",
    re.I,
)
#: A line opening with a short speaker label ending in a colon or angle-bracket handle.
_SPEAKER_LABEL = re.compile(
    r"(?:^|[\n。！？!?；;])[^\S\n]*(?:(?:[-*+•]|\d+[.)、])[^\S\n]+)?"
    r"(?:\[[^\]\n]{0,24}\][^\S\n]*)?(?:\*\*|__|\*|_)?"
    r"(?:<[^<>\n]{1,24}>|(?!我|I\b)[^\s:：*_][^\n:：]{0,32}[：:](?!//))",
    re.I,
)
_FIRST_PERSON = re.compile(r"\bI\b|\bmy\b|我", re.I)
#: A line of three or more backticks or tildes, which opens or closes a fenced block of pasted text (Markdown), with
#: whatever follows it on the line.
FENCE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_PASTED_TAG_NAMES = ("pasted_content", "pasted-text")
#: A speaker's own framing at the head of a clause, after a list marker too (老实说，一般来说，我跟你说，"That said,"):
#: what follows it is their own words.  After a name it is someone else's again: 张三跟你说，…, "a message that
#: said, …".
_OWN_FRAMING = re.compile(
    r"(?:^|(?<=[\n，,;；。.!?！？：:]))\s*(?:(?:[-*+•]|\d+[.)、])\s*)?"
    r"(?:我?(?:(?:一般|总的|总得|总体|整体|具体|简单|严格|相对|通常|对我|对于我)来"
    r"|老实|坦白|直白|简单|实话实|实话|换句话|话|再|虽|不用|照理|按理"
    r"|这么|那么|怎么|所以|也就是|就是|可以|应该|不得不|跟你|和你)说"
    r"|(?:that\s+said|that\s+being\s+said|having\s+said\s+that)\b)",
    re.I,
)
#: The head of an English clause before its first person: a list marker, then words that frame it.  An English
#: self-report stands there: "The rumor that I prefer blue is false" reports no preference.
_ENGLISH_HEAD = (
    r"^\s*(?:(?:[-*+•]|\d+[.)])\s+)?"
    r"(?:(?:honestly|actually|personally|frankly|basically|generally|usually|normally|overall|anyway|also|and|but"
    r"|so|well|now|yes|yeah|yep|no|ok|okay|oh|btw|fyi|tbh|lately|nowadays|in\s+general|in\s+practice|in\s+fact"
    r"|in\s+short|of\s+course|as\s+a\s+rule|for\s+the\s+most\s+part|most\s+of\s+the\s+time|at\s+home|at\s+work"
    r"|by\s+the\s+way|to\s+be\s+honest|for\s+me|as\s+for\s+me|these\s+days)\b[\s,]*)*"
)
#: An everyday self-report -- 我不吃辣, 我从不抽烟, 我对花生过敏, I never drink coffee: the person heads the clause and
#: the value stands straight after the verb or holds it (``_everyday_self_report``).  看, 听 and 说 are not among the
#: verbs: 我看不吃辣的人更健康 is the speaker's view, not a report of themselves; nor is a plan (打算, plan to), whose
#: negation an intention would not keep.  对X过敏 crosses no other 对 and no 的 (我对象对花生过敏 is a partner's).
_EVERYDAY_SELF_REPORT = (
    re.compile(
        r"(?:^|[\s：:])(?:本次|这次|今天|平时|通常|目前|现在|本轮)*"
        r"我(?:本次|这次|今天|平时|通常|个人|一直|目前|现在|本轮|从来|向来|基本|几乎|很少|偶尔|经常|总是|一般|平常|"
        r"每天|早上|中午|晚上|已经|也|还|都|就|只|从|不|没|太|很|更|最|能|会)*"
        r"(?:(?:(?:吃|喝|抽|吸|穿|戴|碰|用|玩|开|住|睡|养|信|爱|讨厌|怕|害怕|戒)"
        r"(?:了|过|着|不了|得了|不惯|得惯)?){1,2}"
        r"|对(?![象面方])[^，,;；。!?！？\n对的]{1,20}?(?:过敏|感兴趣|有兴趣|没兴趣|没有兴趣)(?!的))"
    ),
    re.compile(
        _ENGLISH_HEAD
        + r"(?:I\s+(?:(?:usually|always|often|never|rarely|seldom|sometimes|also|really|just|still|mostly|generally|"
        r"normally)\s+)*(?:(?:do\s+not|don[’']t|cannot|can[’']t|will\s+not|won[’']t)\s+)?"
        r"(?:(?:really|usually|always|often|ever|even)\s+)?"
        r"(?:eat|drink|smoke|wear|drive|play|hate|love|enjoy|dislike|avoid)\b(?:\s+(?:a|an|the)\b)?"
        r"|I(?:\s+am|[’']m)\s+allergic\s+to\b)",
        re.I,
    ),
)
#: An English first person of preference or decision, at the head of its clause as the everyday ones are.
_ENGLISH_SELF_REPORT = re.compile(
    _ENGLISH_HEAD
    + r"(?:I\s+(?:(?:do\s+not|don[’']t)\s+)?(?:prefer|like|want|need|use|choose|decide)\b"
    + r"|my\s+(?:preference|decision|requirement|constraint|habit)\b)",
    re.I,
)
_ENGLISH_FACT = re.compile(
    _ENGLISH_HEAD + r"I\s+(?:am|(?:(?:do\s+not|don[’']t|never|no\s+longer)\s+)?(?:have|live|work))\b", re.I
)
_CJK_CHAR = re.compile(r"[\u3400-\u9fff]")
_SENTENCE_BREAK = re.compile(r"[;；。!?！？\n]|(?<=\.)(?=\s)")
_NOUN_SCRIPT = re.compile(r"[\u30a1-\u30fa\u30fc\u3005\u3400-\u9fff]")
_DURABLE_ADVERB = (
    r"(?:以后|今后|从现在起|长期|始终|一直|每次|每当|默认|平时|通常|惯例|"
    r"\b(?:from now on|long[- ]term|always|every time|whenever|by default|usually|generally)\b)"
)
_DURABLE_DIRECTIVE = re.compile(
    rf"{_DURABLE_ADVERB}|(?:当|在)[^。！？!?;；\n]{{1,80}}时|\bwhen\s+[^.;!?\n]{{1,80}}\b",
    re.I,
)
_LEADING_DURABLE_ADVERB = re.compile(rf"^(?:{_DURABLE_ADVERB}[\s,，、]*)+", re.I)
_DIRECT_REQUEST = re.compile(
    r"(?:请|帮我|麻烦|给我)[^。！？!?;；\n]{0,80}"
    r"(?:写|生成|创建|检查|分析|修改|整理|发送|打开|运行|执行|部署|翻译|总结|回答|做)|"
    r"\bplease\b[^.;!?\n]{0,100}\b(?:write|create|generate|check|analy[sz]e|edit|organize|"
    r"send|open|run|execute|deploy|translate|summari[sz]e|answer|make)\b",
    re.I,
)


def literal_spans(content, text):
    """Exact text with ASCII identifier boundaries; no inferred CJK identity."""
    if not text:
        return ()
    identifier = r"[A-Za-z0-9_.-]"
    left = rf"(?<!{identifier})" if re.match(identifier, text[0]) else ""
    # A terminal full stop closes a sentence; a dot followed by identifier
    # characters still binds a filename/domain/version (blue != blue.txt).
    right = r"(?![A-Za-z0-9_-]|\.(?=[A-Za-z0-9_.-]))" if re.match(identifier, text[-1]) else ""
    return tuple(re.finditer(left + re.escape(text) + right, content))


def bound_literal(content, text):
    return bool(literal_spans(content, text))


def _everyday_self_report(content, left, occurrence):
    """Whether the clause from ``left`` holds an everyday self-report whose verb the value ``occurrence`` stands
    straight after or overlaps.  A value that opens a relative clause (``讨厌吃香菜`` + ``的人``) reports no one."""
    after = CLAUSE_BREAK.search(content, occurrence.end())
    clause = content[left : after.start() if after else len(content)]
    start, end = occurrence.start() - left, occurrence.end() - left
    if clause[end : end + 1] == "的" and _CJK_CHAR.match(clause[end + 1 : end + 2]):
        return False
    return any(
        match.start() <= start and (start < match.end() or not clause[match.end() : start].strip())
        for pattern in _EVERYDAY_SELF_REPORT
        for match in pattern.finditer(clause)
    )


def _iter_pasted_tags(text: str):
    """Yield ``(start, end, closing)`` spans for host ``<pasted_content>`` / ``<pasted-text>`` tags."""
    pos, n = 0, len(text)
    while (lt := text.find("<", pos)) != -1:
        after = lt + 1
        closing = text.startswith("/", after)
        name_at = after + 1 if closing else after
        matched = next(
            (
                name
                for name in _PASTED_TAG_NAMES
                if (seg := text[name_at : name_at + len(name)]).isascii() and seg.lower() == name
            ),
            None,
        )
        if matched is not None:
            tail = name_at + len(matched)
            boundary = tail == n or not (text[tail].isalnum() or text[tail] == "_")
            gt = text.find(">", tail)
            nl = text.find("\n", tail)
            if boundary and gt != -1 and (nl == -1 or gt < nl):
                yield lt, gt + 1, closing
                pos = gt + 1
                continue
        pos = after


iter_pasted_tags = _iter_pasted_tags


def _outside_pasted_tags(before: str) -> tuple[bool, str]:
    """Return whether a host ``<pasted_content>`` block stays open, plus ``before`` without closed blocks."""
    if "<" not in before:
        return False, before
    kept: list[str] = []
    depth = 0
    start = 0
    for tag_start, tag_end, closing in _iter_pasted_tags(before):
        if not closing:
            if depth == 0:
                kept.append(before[start:tag_start])
                kept.append("\n")
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0:
                start = tag_end
    if depth == 0:
        kept.append(before[start:])
    return depth > 0, "".join(kept)


def outside_host_paste(content: str) -> str:
    """Return authored framing, keeping text on either side of a pasted document separate."""
    return _outside_pasted_tags(content)[1]


def in_host_pasted_block(content: str, start: int, end: int | None = None) -> bool:
    """Whether the span ``[start, end)`` lies inside or wraps a host ``<pasted_content>`` / ``<pasted-text>`` block."""
    if start < 0 or "<" not in content:
        return False
    if _outside_pasted_tags(content[:start])[0]:
        return True
    stop = start if end is None else max(start, end)
    return any(tag_start >= start and tag_end <= stop for tag_start, tag_end, _ in _iter_pasted_tags(content))


def _outside_fences(before: str) -> tuple[bool, str]:
    """Whether a fenced or host-pasted block is open at the end of ``before``, and ``before`` without the blocks in it.
    A Markdown block opens on a line of three or more backticks or tildes, and closes only on a line of the same
    character, at least as long, with nothing after it (CommonMark): inside a tilde block a backtick line is text."""
    pasted_open, before = _outside_pasted_tags(before)
    kept, opened, start = [], None, 0
    for match in FENCE.finditer(before):
        marks, rest = match.group(1), match.group(2)
        if opened is None:
            if marks[0] != "`" or "`" not in rest:  # a backtick fence's info string holds no backtick
                kept.append(before[start : match.start()])
                opened = (marks[0], len(marks))
        elif marks[0] == opened[0] and len(marks) >= opened[1] and not rest.strip():
            opened, start = None, match.end()
    if opened is None:
        kept.append(before[start:])
    return pasted_open or (opened is not None), "".join(kept)


#: The mark that closes each opening quotation mark; straight marks do both.
_CLOSING_MARK = {"“": "”", "「": "」", "『": "』", "‘": "’", '"': '"', "'": "'"}
#: What a straight single quotation mark opens after: the line's start, a space, an opening bracket or mark.
_SINGLE_OPENS_AFTER = frozenset('\n \t([{（【“‘「『"')
#: What follows a straight single quotation mark that closes: a space, punctuation, a closing mark or the end.
_SINGLE_CLOSES_BEFORE = frozenset('\n \t.,!?;:)]}。，！？；：）】」』"”’')
#: A decade or a year cut to two digits, after its apostrophe: the '90s, class of '99.
_ELIDED_YEAR = re.compile(r"\d\ds?\b")
#: Punctuation that ends or parts a clause: Chinese marks anywhere, a comma, colon, semicolon, question or exclamation
#: mark or full stop before a space or the end (not the joints of host:8443 or v3.1).
_CLAUSE_PUNCTUATION = re.compile(r"[。，；：！？、]|[,;:!?.](?=\s|$)")
#: A word of a quoted span: a Latin word or an identifier with its joints, or a run of Chinese characters.
_QUOTED_WORD = re.compile(rf"[A-Za-z0-9][A-Za-z0-9'’._:/-]*|{_CJK_CHAR.pattern}+")
#: Verbs that make even a title-cased English span or an unspaced Chinese span a statement.
_QUOTED_STATEMENT = re.compile(r"\b(?:is|are|was|were|runs?|uses?|listens?)\b|\S(?:是|不吃|使用|改成|设为)\S", re.I)
#: A temporal clause supplies an action beside its time, regardless of the action's spelling or capitalisation.
_QUOTED_TIME_CLAUSE = re.compile(
    r"\S+\s+\S+\s+(?:on\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tomorrow)\b"
    r"|(?:周[一二三四五六日天]|今天|明天|昨天)\S+",
    re.I,
)
#: A source introducing quoted words at the end of its clause, or a colon immediately before them.  称 is that verb,
#: not the second character of 名称; a copula may stand between the source and the quotation (通知是).
_QUOTE_INTRODUCER = re.compile(
    r"(?:\b(?:said|says|wrote|writes)\b|写着|说道|表示|公告|通知|(?<!名)称|说)\s*(?:是)?\s*$|[:：]\s*$",
    re.I,
)
#: Explicit naming keeps even a long name in the writer's statement.
_QUOTE_NAMING = re.compile(r"\b(?:call(?:ed)?\s+(?:it|this|that)|nam(?:e|ed))\s*$|(?:叫|名为|称为)\s*$", re.I)
#: A conjunction after a quotation ends its clause rather than opening a possessive's noun phrase.
_AFTER_QUOTE = re.compile(r"\s+(?:and|but|or|so|yet|then)\b", re.I)
#: A determiner or another possessive introduces a plural possessor whose head is a lower-case common noun.  A
#: capitalised name (The Alps) is not one, so the mark after it closes the quotation.
_PLURAL_POSSESSOR = re.compile(
    r"(?:\b(?:[Tt]he|[Tt]hese|[Tt]hose|[Oo]ur|[Tt]heir|[Yy]our|[Ii]ts|[Mm]y|[Aa]ll"
    r"|[Ss]ome|[Mm]any|[Ss]everal|[Bb]oth|[Oo]ther)\s+|['’]s\s+)[a-z]+s$"
)


def _internal_mark(text: str, at: int) -> bool:
    """Whether the ``'`` or ``’`` at ``at`` sits inside a word, or before a decade or a year (``_ELIDED_YEAR``)."""
    before = text[at - 1] if at else ""
    after = text[at + 1 : at + 2]
    return ((before.isalnum() or before == "_") and (after.isalnum() or after == "_")) or (
        _ELIDED_YEAR.match(text, at + 1) is not None
    )


def _later_closer(text: str, at: int, mark: str) -> bool:
    """A matching closer after ``at``.  A nested quotation of the same mark is read past: its opening mark does not
    mean that no closer follows.  A word-internal apostrophe (``_internal_mark``) closes nothing."""
    depth = 0
    for later in range(at + 1, len(text)):
        if text[later] != mark or _internal_mark(text, later):
            continue
        if _opening_quote(text, later):
            depth += 1
            continue
        before, after = text[later - 1], text[later + 1 : later + 2]
        if (not before.isspace() or mark == "’") and (not after or after in _SINGLE_CLOSES_BEFORE):
            if depth:
                depth -= 1
                continue
            return True
    return False


def _apostrophe(text: str, at: int, opening: int | None) -> bool:
    """Whether the ``'`` or ``’`` at ``at`` is an apostrophe rather than a quotation mark: between word characters
    (Orchard's, don't), after the s that ends a plural (the users' choices), or before a decade or a year cut to two
    digits (``_ELIDED_YEAR``).  After s inside a quotation, the possessor's head is a lower-case common noun
    (``_PLURAL_POSSESSOR``), so a capitalised name closes, and a later closer (``_later_closer``) must follow; a
    conjunction (``_AFTER_QUOTE``) resumes the writer's clause instead."""
    before = text[at - 1] if at else ""
    after = text[at + 1 : at + 2]
    if _internal_mark(text, at):
        return True
    if before in ("s", "S") and at >= 2 and text[at - 2].isalnum() and after in (" ", "\t"):
        return opening is None or (
            _PLURAL_POSSESSOR.search(text[opening + 1 : at]) is not None
            and _AFTER_QUOTE.match(text, at + 1) is None
            and _later_closer(text, at, _CLOSING_MARK[text[opening]])
        )
    return False


def _opening_quote(text: str, at: int) -> bool:
    if text[at] != "'":
        return text[at] in _CLOSING_MARK
    before = text[at - 1] if at else "\n"
    after = text[at + 1 : at + 2]
    return before in _SINGLE_OPENS_AFTER and bool(after) and not after.isspace()


def _scan_quotes(text: str, *, through: int | None = None) -> tuple[list[tuple[int, int]], list[tuple[str, int]]]:
    """Return outermost quoted spans and still-open marks while skipping apostrophes."""
    spans: list[tuple[int, int]] = []
    opened: list[tuple[str, int]] = []
    for at, char in enumerate(text[:through]):
        closes = next((depth for depth in range(len(opened) - 1, -1, -1) if opened[depth][0] == char), None)
        opening = opened[closes][1] if closes is not None else None
        if char in ("'", "’") and _apostrophe(text, at, opening):
            continue
        before = text[at - 1] if at else "\n"
        after = text[at + 1] if at + 1 < len(text) else "\n"
        if closes is not None and (char != "'" or (not before.isspace() and after in _SINGLE_CLOSES_BEFORE)):
            start = opened[closes][1]
            del opened[closes:]
            if not opened:
                spans.append((start, at + 1))
        elif _opening_quote(text, at):
            opened.append((_CLOSING_MARK[char], at))
    return spans, opened


def _reported(span: str, context: str) -> bool:
    """Whether a quoted span reports someone else's clause rather than naming a term, identifier, or value."""
    if _CLAUSE_PUNCTUATION.search(span):
        return True
    if _QUOTE_NAMING.search(context):
        return False
    words = _QUOTED_WORD.findall(span)
    statement = _QUOTED_STATEMENT.search(span) and (len(words) > 1 or _CJK_CHAR.search(span))
    introduced = _QUOTE_INTRODUCER.search(context) and (len(words) > 1 or _CJK_CHAR.search(span))
    return bool(statement or introduced or _QUOTED_TIME_CLAUSE.search(span)) or (
        len(words) > 1 and not all(word[0].isupper() or word[0].isdigit() for word in words)
    )


def unquoted(text: str) -> str:
    """``text`` without the quotations it holds (``_scan_quotes``) that report someone's words (``_reported``).  A
    term, a name or a value its writer sets off in quotation marks stays (We call it "Orchard"; port 8443)."""
    kept: list[str] = []
    last = 0
    for start, end in _scan_quotes(text)[0]:
        context = CLAUSE_BREAK.split(text[:start])[-1]
        if _reported(text[start + 1 : end - 1], context):
            kept.extend((text[last:start], " "))
            last = end
    kept.append(text[last:])
    return "".join(kept)


def quoted_at(content: str, position: int) -> bool:
    """Whether ``position`` stands in quoted text: inside a fenced block, inside a quotation still open, or on a quoted
    line (``> ...``).  Quotation marks are read outside fenced blocks: code's own (``'"'``) open none."""
    before = content[:position]
    fenced, outside = _outside_fences(before)
    line = before[before.rfind("\n") + 1 :]
    return (
        fenced
        or bool(_scan_quotes(outside + content[position:], through=len(outside))[1])
        or line.lstrip().startswith(">")
    )


def _pasted_at(content: str, position: int) -> bool:
    """Quoted text (``quoted_at``), or text after a speaker's label; labels are read outside fenced blocks too: code's
    own (``x: int``) marks no speaker."""
    return quoted_at(content, position) or _SPEAKER_LABEL.search(_outside_fences(content[:position])[1]) is not None


def _span_fenced_or_blockquoted(span_text: str) -> bool:
    """Detect fenced, host-pasted, or blockquoted spans without matching inline quotes or headings."""
    return (
        FENCE.search(span_text) is not None
        or any(True for _ in _iter_pasted_tags(span_text))
        or any(line.lstrip().startswith(">") for line in span_text.splitlines())
    )


def _span_wholly_quoted(span_text: str) -> bool:
    stripped = span_text.strip()
    if len(stripped) < 2 or stripped[0] not in _CLOSING_MARK:
        return False
    spans, opened = _scan_quotes(stripped)
    return not opened and spans == [(0, len(stripped))]


def _span_self_enclosed_or_pasted(span_text: str) -> bool:
    """Detect fenced, host-pasted, blockquoted, speaker-labelled or wholly quoted spans without first-person tokens."""
    return (
        _span_fenced_or_blockquoted(span_text)
        or _span_wholly_quoted(span_text)
        or _SPEAKER_LABEL.match(span_text.strip()) is not None
    )


def in_fenced_or_blockquoted_text(
    content: str, quote: str, *, start: int | None = None, end: int | None = None
) -> bool:
    """Whether ``quote`` lies inside a fenced code block, host paste tag, or Markdown blockquote."""
    at = start if start is not None else content.find(quote) if quote else -1
    if at < 0:
        return False
    before = content[:at]
    line = before[before.rfind("\n") + 1 :]
    return (
        _outside_fences(before)[0]
        or line.lstrip().startswith(">")
        or _span_fenced_or_blockquoted(content[at : (end if end is not None else at + len(quote))])
    )


_SINGLE_TITLE_WORD_HEADER = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])?\s*(?:\*\*|__)?[A-Z][a-z]+(?:\*\*|__)?:\s*\n")


def in_transcript_speaker_block(content: str, start: int, end: int) -> bool:
    """Whether a span sits inside a forwarded/transcript speaker block in its current paragraph."""
    if start < 0:
        return False
    para_start = max((m.end() for m in _BLANK_LINE.finditer(content, 0, start)), default=0)
    para_before = _outside_fences(content[para_start:start])[1]
    para_span = _outside_fences(content[para_start:end])[1]
    line_start = content.rfind("\n", para_start, start) + 1
    if (
        FORWARDED_HEADER.match(para_before) is not None
        or _TRANSCRIPT_HEADER.search(para_span) is not None
        or _SPEAKER_LINE.search(_outside_fences(content[line_start:end])[1]) is not None
        or (_SPEAKER_LINE.search(para_span) is not None and not _SINGLE_TITLE_WORD_HEADER.match(para_span))
    ):
        return True
    return (
        _TURN_HEADER_LINE.search(para_before) is not None
        and len(_TURN_HEADER_LINE.findall(_outside_fences(content)[1])) >= 2
    )


def lines_naming_speaker(content: str, start: int, *, limit: int = 200) -> tuple[str, ...]:
    """The lines above ``start`` that may say whose words stand there, in reading order.

    These are the message's own forwarding line, the nearest line of the same paragraph that opens like a label, and
    the line opening a fence that is still open. A name, a heading and a key before its value share that shape, so the
    lines are for a reader to weigh and settle nothing by themselves.
    """
    before = content[:start]
    fenced, outside = _outside_fences(before)
    forwarded = FORWARDED_HEADER.match(before)
    found = [forwarded.group().strip()] if forwarded is not None else []
    outside = outside.rstrip() if fenced else outside
    paragraph = outside[max((blank.end() for blank in _BLANK_LINE.finditer(outside)), default=0) :]
    if labels := [label.start() for label in _SPEAKER_LABEL.finditer(paragraph)]:
        found.append(paragraph[labels[-1] :].lstrip("\n。！？!?；; \t").split("\n", 1)[0].strip())
    if fenced:
        found.extend([opening.group().strip() for opening in FENCE.finditer(before)][-1:])
    return tuple(dict.fromkeys(line[:limit] for line in found if line))


def in_pasted_text(content: str, quote: str, *, start: int | None = None, end: int | None = None) -> bool:
    """Whether a cited span stands in pasted, fenced, blockquoted, speaker-labelled, or open-quoted text."""
    at = start if start is not None else content.rfind(quote) if quote else -1
    if at < 0:
        return False
    stop = end if end is not None else at + len(quote)
    persons = [match.start() for match in _FIRST_PERSON.finditer(content, at, stop)]
    if not persons:
        return _pasted_at(content, at) or _span_self_enclosed_or_pasted(content[at:stop])
    return any(_pasted_at(content, position) for position in persons)


def _after_a_label(content: str) -> bool:
    """Whether a first-person token follows a speaker label line."""
    label = _SPEAKER_LABEL.search(content)
    return label is not None and _FIRST_PERSON.search(content, label.end()) is not None


_OPENING_PREFERENCE = re.compile(r"^\s*(?:(?:平时|通常|一向|向来|更)\s*)?(?:习惯|偏好)(?:使用|选择|用(?!法))[ \t]*")


def _match_opening_preference_end(content: str) -> int | None:
    """Return value offset for a subjectless leading Chinese preference clause, or ``None``."""
    matched = _OPENING_PREFERENCE.match(content)
    return matched.end() if matched is not None else None


def _clause_left(text: str, pos: int, pattern: re.Pattern[str] = CLAUSE_BREAK) -> int:
    return max((m.end() for m in pattern.finditer(text, 0, pos)), default=0)


def _opening_preference_value(content, value_text, bounds: tuple[int, int]) -> bool:
    """Identify a standalone opening preference whose complete value lies in the cited span."""
    start = _match_opening_preference_end(content)
    if start is None:
        return False
    end = start + len(value_text)
    if not bounds[0] <= start < end <= bounds[1] or not content.startswith(value_text, start):
        return False
    # A partial value must not cut a relative clause or leave a qualifier outside the evidence.
    tail = content[end:].lstrip(" \t")
    if tail and CLAUSE_BREAK.match(tail) is None:
        return False
    _, sentence_end = sentence_bounds(content, start, end)
    return not content[sentence_end:].strip()


def self_report_bound(content, value_text, *, kind=None, opening_evidence: tuple[int, int] | None = None):
    """Bind singular self-report to the value's clause, never to a third party.

    This deliberately does not equate a team, a possessive third-party noun,
    or a quoted first-person sentence with the current user. Positioned evidence from the full source also
    allows a self-report that begins with a preference verb and omits its subject.
    """
    unframed = _OWN_FRAMING.sub("", content)
    if not value_text or _REPORTED_SELF.search(unframed) or _after_a_label(unframed):
        return False
    if opening_evidence is not None:
        return kind == "preference" and _opening_preference_value(content, value_text, opening_evidence)
    for occurrence in literal_spans(content, value_text):
        left = _clause_left(content, occurrence.start())
        if _everyday_self_report(content, left, occurrence):
            return True
        # Include the value: a faithful negative value may itself contain the
        # assertion verb ("我" + "不喜欢蓝色", "I" + "do not like blue").
        prefix = content[left : occurrence.end()]
        # A bare 我 is grammatical first person; 我的X requires the exact
        # preference/decision attribute, not an arbitrary person owned by 我.
        chinese = re.search(
            r"(?:^|[\s：:])(?:本次|这次|今天|平时|通常|目前|现在|本轮)*"
            r"我(?:本次|这次|今天|平时|通常|个人|一直|目前|现在|本轮|更|最|不|很|也|还)*"
            r"(?:在[^，,;；。!?！？\n]{1,80}?)?(?:喜欢|偏好|需要|想要|选择|决定|要求|使用|习惯|希望|认可|接受|禁止|不许|不准)"
            r"|(?:^|[\s：:])我的(?:偏好|喜好|决定|要求|约束|习惯)",
            prefix,
        )
        english = _ENGLISH_SELF_REPORT.search(prefix)
        if kind == "fact":
            chinese = chinese or re.search(r"(?:^|[\s：:])我(?:不|没)?(?:是|有|住在|工作于)", prefix)
            english = english or _ENGLISH_FACT.search(prefix)
        if chinese or english:
            return True
    return False


def _condition_text(text):
    # NFC/whitespace changes preserve identifiers; no case folding or aliases.
    text = " ".join(unicodedata.normalize("NFC", text).split()).strip()
    if text.startswith("当") and text.endswith("时") and len(text) > 3:
        return text[1:-1].strip()
    if text.endswith("时") and len(text) > 2 and not text[-2].isdigit():
        return text[:-1].strip()
    matched = re.fullmatch(r"when\s+(.+)", text, re.I)
    return matched.group(1).strip() if matched else text


def _norm_lines(text: str) -> str:
    return "\n".join(" ".join(unicodedata.normalize("NFC", line).split()) for line in text.splitlines())


def _condition_candidates(condition: str) -> tuple[str, ...]:
    normalized = " ".join(unicodedata.normalize("NFC", condition).split())
    return tuple(dict.fromkeys((normalized, _condition_text(normalized))))


def is_single_sentence(text: str) -> bool:
    """Whether ``text`` contains no internal sentence or semicolon boundary."""
    stripped = text.strip().rstrip("。！？!?.；;")
    return bool(stripped) and _SENTENCE_BREAK.search(stripped) is None


def condition_in_sentence(sentence, condition):
    """Return whether a proposed condition (or its unwrapped wording) appears literally in one sentence."""
    if any(type(value) is not str or not value.strip() for value in (sentence, condition)):
        return False
    normalized = _norm_lines(sentence)
    return any(candidate and bound_literal(normalized, candidate) for candidate in _condition_candidates(condition))


def condition_supports_value(content, condition, value_text):
    """Require a proposed condition beside the value it is said to govern."""
    if any(type(value) is not str or not value.strip() for value in (content, condition, value_text)):
        return False
    normalized_content = _norm_lines(content)
    normalized_value = " ".join(unicodedata.normalize("NFC", value_text).split())
    candidates = _condition_candidates(condition)
    for occurrence in literal_spans(normalized_content, normalized_value):
        left = _clause_left(normalized_content, occurrence.start(), _SENTENCE_BREAK)
        after = _SENTENCE_BREAK.search(normalized_content, occurrence.end())
        assertion = normalized_content[left : after.start() if after else len(normalized_content)]
        if any(candidate and bound_literal(assertion, candidate) for candidate in candidates):
            return True
    return False


def is_transient_request(content):
    """Recognize an execution request that lacks a durable applicability cue."""
    if type(content) is not str or not content.strip():
        return False
    return bool(_DIRECT_REQUEST.search(content) and not _DURABLE_DIRECTIVE.search(content))


#: An example, which shows what might be said rather than says it (举例, 示例, "for example", "Example: …").
_EXAMPLE = re.compile(r"举例|示例|\b(?:for example|example:)", re.I)


def attributed_to_another(content: str) -> bool:
    """Whether the text gives what it says to anyone but its writer: reported speech (``REPORTED_SPEECH``), a speaker
    before what they said (``_SAID_BY_ANOTHER``), a line opening with their name (``_SPEAKER_LINE``) or an example
    (``_EXAMPLE``), outside the writer's own framing (``老实说，``, ``That said,``).  The one check that claims and
    corrections are read by; the writer's own ``我表示…`` stays theirs."""
    unframed = _OWN_FRAMING.sub("", content)
    return bool(
        REPORTED_SPEECH.search(content)
        or _EXAMPLE.search(content)
        or _SAID_BY_ANOTHER.search(unframed)
        or _SPEAKER_LINE.search(unframed)
    )


def first_person_reference(content):
    """Return whether direct text refers to its verified speaker in first person."""
    if type(content) is not str or REPORTED_SPEECH.search(content):
        return False
    return re.search(r"(?:\b(?:I|me|my|mine|myself)\b|我|我的|本人)", content, re.I) is not None


def without_topic_particle(text: str) -> str:
    """``text`` without the particle that makes a Japanese phrase the topic of its sentence."""
    stripped = text.strip()
    return next((stripped[: -len(p)] for p in ("には", "では", "は") if stripped.endswith(p)), stripped)


def _ends_inside_compound(context: str, phrase: str) -> bool:
    """Whether every mention in ``context`` continues the noun ``phrase`` ends with, and so names something else.

    A particle closed the phrase where it was stated. Kanji or katakana straight after it here build a longer noun
    (``本番環境`` in ``本番環境以外``), as identifier characters do for ``blue`` in ``blue.txt``.
    """
    mentions = literal_spans(context, phrase) if _NOUN_SCRIPT.match(phrase[-1]) else ()
    ends = [mention.end() for mention in mentions]
    return bool(ends) and all(_NOUN_SCRIPT.match(context, end) for end in ends)


def matched_condition_span(context: str, condition: str) -> str | None:
    """Return the matched condition span in ``context``, unwrapping Japanese topic particles or durable adverbs."""
    text = _condition_text(condition)
    if not text:
        return None
    candidates = [text]
    bare = without_topic_particle(text)
    if bare != text and len(bare) >= 4 and not _ends_inside_compound(context, bare):
        candidates.append(bare)
    stripped = _condition_text(_LEADING_DURABLE_ADVERB.sub("", condition.strip()))
    if len(stripped) >= 4 and stripped not in candidates:
        candidates.append(stripped)
    return next((c for c in candidates if preserves_qualifiers(context, c, polarity_only=True)), None)


def conditions_match(conditions, context_text):
    """Match explicit present conditions without inventing scope or relative-time provenance."""
    if not conditions:
        return True
    if not isinstance(conditions, (list, tuple)) or type(context_text) is not str:
        return False
    context = " ".join(unicodedata.normalize("NFC", context_text).split())
    if UNASSERTED_CONTEXT.search(context):
        return False
    for condition in conditions:
        if type(condition) is not str or not condition.strip() or RELATIVE_SCOPE.search(condition):
            return False
        text = matched_condition_span(context, condition)
        if not text:
            return False
        for occurrence in literal_spans(context, text):
            left = _clause_left(context, occurrence.start())
            after = CLAUSE_BREAK.search(context, occurrence.end())
            if AUTHORITY_QUESTION.search(context[left : after.end() if after else len(context)]):
                return False
    return True


def preserves_qualifiers(content, text, *, conditions=(), polarity_only=False):
    """Reject a substring which drops its clause's polarity or restriction.

    The full negative clause remains valid. All matching occurrences must be
    unambiguous because the current resume contract has no character offsets.
    """
    if not text:
        return False
    occurrences = literal_spans(content, text)
    for occurrence in occurrences:
        at, end = occurrence.span()
        left = _clause_left(content, at)
        quoted_tail = content[at:end].rstrip(" \t\r\"“”’'")
        if quoted_tail and (
            quoted_tail[-1] in "，,;；。!?！？\n"
            or (quoted_tail[-1] == "." and (end >= len(content) or content[end].isspace()))
        ):
            right = end
        else:
            after = CLAUSE_BREAK.search(content, end)
            right = after.start() if after else len(content)
        # Explicit conditions retain their own negation (e.g. 未授权). They do
        # not justify dropping a separate prohibition from the asserted value.
        covered = [
            match.span()
            for condition in conditions
            for match in literal_spans(content, condition)
            if left <= match.start() and match.end() <= right
        ]
        markers = POLARITY if polarity_only else QUALIFIER
        if any(
            (m.start() < at or m.end() > end) and not any(a <= m.start() and m.end() <= b for a, b in covered)
            for m in markers.finditer(content, left, right)
        ):
            return False
    return bool(occurrences)


def asserted_marker(pattern, content):
    """Whether ``content`` asserts one of ``pattern``'s markers: not asked, not under a condition or a supposition,
    and with the marker's qualifiers kept."""
    return not (AUTHORITY_QUESTION.search(content) or CONDITIONAL.search(content)) and any(
        preserves_qualifiers(content, match.group()) for match in pattern.finditer(content)
    )
