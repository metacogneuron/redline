"""
Package RedlineWriter.oxt for LibreOffice Writer.

Run from the repository root or from integrations/libreoffice/:
    python integrations/libreoffice/build_oxt.py

Produces:
    integrations/libreoffice/RedlineWriter.oxt
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent
SCRIPT_PATH = HERE / "redline_writer.py"
OUTPUT_OXT = HERE / "RedlineWriter.oxt"

MANIFEST_XML = """<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="http://openoffice.org/2001/manifest">
  <manifest:file-entry
      manifest:full-path="Addons.xcu"
      manifest:media-type="application/vnd.sun.star.configuration-data"/>
  <manifest:file-entry
      manifest:full-path="redline_writer.py"
      manifest:media-type="application/vnd.sun.star.uno-component;type=Python"/>
</manifest:manifest>
"""

DESCRIPTION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<description
    xmlns="http://openoffice.org/extensions/description/2006"
    xmlns:d="http://openoffice.org/extensions/description/2006"
    xmlns:xlink="http://www.w3.org/1999/xlink">
  <identifier value="org.metacogneuron.redline.writer"/>
  <version value="1.1.0"/>
  <display-name>
    <name lang="en">Redline Writing Assistant</name>
  </display-name>
  <publisher>
    <name xlink:href="https://github.com/metacogneuron/redline" lang="en">Redline</name>
  </publisher>
  <extension-description>
    <src xlink:href="description/desc_en.txt" lang="en"/>
  </extension-description>
  <dependencies>
    <OpenOffice.org-minimal-version value="4.0" d:name="LibreOffice 6.0+"/>
  </dependencies>
</description>
"""

DESC_EN_TXT = (
    "Local, deterministic grammar, clarity, conciseness, and tone proofreader "
    "for LibreOffice Writer. Adds a Redline menu with an interactive review panel "
    "and formatting-preserving surgical edits.\n"
)

ADDONS_XCU = """<?xml version="1.0" encoding="UTF-8"?>
<oor:component-data
    xmlns:oor="http://openoffice.org/2001/registry"
    xmlns:xs="http://www.w3.org/2001/XMLSchema"
    oor:name="Addons"
    oor:package="org.openoffice.Office">
  <node oor:name="AddonUI">
    <node oor:name="OfficeMenuBar">
      <node oor:name="org.metacogneuron.redline.writer.menu" oor:op="replace">
        <prop oor:name="Title" oor:type="xs:string">
          <value xml:lang="en">Redline</value>
        </prop>
        <prop oor:name="Target" oor:type="xs:string">
          <value>_self</value>
        </prop>
        <prop oor:name="Context" oor:type="xs:string">
          <value>com.sun.star.text.TextDocument</value>
        </prop>
        <node oor:name="Submenu">
          <node oor:name="m01_panel" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>service:org.metacogneuron.redline.writer.Executor?open_panel</value>
            </prop>
            <prop oor:name="Title" oor:type="xs:string">
              <value xml:lang="en">Open Review Panel...</value>
            </prop>
            <prop oor:name="Target" oor:type="xs:string">
              <value>_self</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
          <node oor:name="m02_sep" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>private:separator</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
          <node oor:name="m03_standard" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>service:org.metacogneuron.redline.writer.Executor?standard</value>
            </prop>
            <prop oor:name="Title" oor:type="xs:string">
              <value xml:lang="en">Quick Fix Selection (Standard)</value>
            </prop>
            <prop oor:name="Target" oor:type="xs:string">
              <value>_self</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
          <node oor:name="m04_academic" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>service:org.metacogneuron.redline.writer.Executor?academic</value>
            </prop>
            <prop oor:name="Title" oor:type="xs:string">
              <value xml:lang="en">Quick Fix Selection (Academic)</value>
            </prop>
            <prop oor:name="Target" oor:type="xs:string">
              <value>_self</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
          <node oor:name="m05_concise" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>service:org.metacogneuron.redline.writer.Executor?concise</value>
            </prop>
            <prop oor:name="Title" oor:type="xs:string">
              <value xml:lang="en">Quick Fix Selection (Concise)</value>
            </prop>
            <prop oor:name="Target" oor:type="xs:string">
              <value>_self</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
          <node oor:name="m06_casual" oor:op="replace">
            <prop oor:name="URL" oor:type="xs:string">
              <value>service:org.metacogneuron.redline.writer.Executor?casual</value>
            </prop>
            <prop oor:name="Title" oor:type="xs:string">
              <value xml:lang="en">Quick Fix Selection (Casual)</value>
            </prop>
            <prop oor:name="Target" oor:type="xs:string">
              <value>_self</value>
            </prop>
            <prop oor:name="Context" oor:type="xs:string">
              <value>com.sun.star.text.TextDocument</value>
            </prop>
          </node>
        </node>
      </node>
    </node>
  </node>
</oor:component-data>
"""


def build() -> Path:
    # Validate XML files before writing the extension archive
    for name, content in (
        ("META-INF/manifest.xml", MANIFEST_XML),
        ("description.xml", DESCRIPTION_XML),
        ("Addons.xcu", ADDONS_XCU),
    ):
        ET.fromstring(content)

    script_text = SCRIPT_PATH.read_text(encoding="utf-8")
    with zipfile.ZipFile(OUTPUT_OXT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("META-INF/manifest.xml", MANIFEST_XML)
        zf.writestr("description.xml", DESCRIPTION_XML)
        zf.writestr("description/desc_en.txt", DESC_EN_TXT)
        zf.writestr("Addons.xcu", ADDONS_XCU)
        zf.writestr("redline_writer.py", script_text)

    print(f"Built {OUTPUT_OXT} ({OUTPUT_OXT.stat().st_size} bytes)")
    return OUTPUT_OXT


if __name__ == "__main__":
    build()
