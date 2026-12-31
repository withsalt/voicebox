namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>有序运行期生命周期参与者契约，按确定 DAG 拓扑启动、逆序停机与释放，消灭 26 属性 RuntimeBindings。</summary>
internal interface ILifecycleParticipant : IAsyncDisposable
{
    string Name { get; }

    Task StartAsync(CancellationToken cancellationToken);

    Task StopAsync();
}
