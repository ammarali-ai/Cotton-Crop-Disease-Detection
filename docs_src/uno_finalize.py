"""Open a .docx in LibreOffice (headless), update every index/field (TOC, lists of
figures and tables, page numbers), then save the .docx again and export a PDF."""
import os, subprocess, sys, time
import uno
from com.sun.star.beans import PropertyValue


def prop(n, v):
    p = PropertyValue(); p.Name = n; p.Value = v; return p


def main(paths):
    port = 2083
    proc = subprocess.Popen(["soffice", "--headless", "--invisible", "--norestore",
                             f"--accept=socket,host=localhost,port={port};urp;"])
    ctx = None
    for _ in range(60):
        try:
            local = uno.getComponentContext()
            res = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
            ctx = res.resolve(f"uno:socket,host=localhost,port={port};urp;StarOffice.ComponentContext")
            break
        except Exception:
            time.sleep(1)
    desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
    for path in paths:
        url = uno.systemPathToFileUrl(os.path.abspath(path))
        doc = desktop.loadComponentFromURL(url, "_blank", 0, (prop("Hidden", True),))
        for _ in range(2):
            idx = doc.getDocumentIndexes()
            for i in range(idx.getCount()):
                idx.getByIndex(i).update()
            doc.getTextFields().refresh()
        doc.storeToURL(url, (prop("FilterName", "MS Word 2007 XML"),))
        pdf = uno.systemPathToFileUrl(os.path.abspath(path[:-5] + ".pdf"))
        doc.storeToURL(pdf, (prop("FilterName", "writer_pdf_Export"),))
        doc.close(True)
        print("finalised", path)
    try:
        desktop.terminate()
    except Exception:
        pass
    proc.wait(timeout=30)


if __name__ == "__main__":
    main(sys.argv[1:])
