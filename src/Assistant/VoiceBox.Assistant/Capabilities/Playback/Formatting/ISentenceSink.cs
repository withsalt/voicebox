namespace VoiceBox.Assistant.Capabilities.Playback.Formatting;

/// <summary>分句结果直通消费契约，消除队列中的临时句子列表缓冲。</summary>
internal interface ISentenceSink
{
    void OnSentence(string sentence);
}
