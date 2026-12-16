import asyncio
from mcp.server.mcpserver import MCPServer
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter

mcp_server = MCPServer(name="mineru-parser")


@mcp_server.tool()
async def parse_pdf(
    pdf_path: str,
    page_range: str = "1-20",
    save_dir: str = "保存path",
) -> str:
    """使用 MinerU 解析 PDF 文件，返回 Markdown 内容。

    Args:
        pdf_path: PDF 文件的本地路径
        page_range: 页码范围，如 "1-20"，默认解析前 20 页
        save_dir: 解析结果保存目录
    """
    parser = MinerUApiParser(
        api_url="http://127.0.0.1:8000",
        tier="standard",
        include_images=True,
    )

    result = await parser.parse_async(
        pdf_path,
        page_range=page_range,
        cancel_on_cancel=True,
    )

    result.save(FileBasedDataWriter(save_dir))

    return result.markdown()


if __name__ == "__main__":
    #避免与8000冲突
    mcp_server.run(transport="sse", host="0.0.0.0", port=8001)